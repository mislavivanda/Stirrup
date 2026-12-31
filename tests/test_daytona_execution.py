"""Tests for DaytonaCodeExecToolProvider backend."""

from __future__ import annotations

import asyncio
import importlib
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from unittest.mock import AsyncMock, MagicMock, create_autospec, patch

import anyio
import pytest

# Skip all tests in this module if daytona package is not installed
pytest.importorskip("daytona")

from daytona.v2 import (
    DISABLED,
    AsyncFileSystemService,
    AsyncImagesService,
    AsyncSandbox,
    ImageBuilder,
    InternalServerError,
    InvalidFilePathError,
    LimitExceededError,
    NotFoundError,
    ProcessResult,
    ProcessStartFailedError,
    QueueTimeoutError,
    RequestTimeoutError,
    SandboxCreateConnectionError,
    SandboxTerminalStateError,
)
from daytona.v2 import FileNotFoundError as DaytonaFileNotFoundError
from daytona.v2.daytona import AsyncDaytona as AsyncDaytonaV2

from stirrup.tools.code_backends import daytona as backend
from stirrup.tools.code_backends.base import OutputSourceRoot
from stirrup.tools.code_backends.daytona import DaytonaCodeExecToolProvider

WORK_DIR = "/root"
SANDBOX_ID = "sbx_test"


def _finished(stdout: str = "", stderr: str = "", exit_code: int = 0) -> ProcessResult:
    return ProcessResult(process_id="p_1", reason="exited", exit_code=exit_code, stdout=stdout, stderr=stderr)


def _image(status: str, error: str | None = None) -> MagicMock:
    return MagicMock(id="img_built", status=status, error=error)


# The mocks are specced on the real SDK classes, so a call that the SDK would not accept fails the test.


@pytest.fixture
def sandbox() -> MagicMock:
    """A started sandbox. Commands succeed, and path lookups return the path they were given."""

    def run(_command: str | None = None, *, argv: tuple[str, ...] | None = None, **_: object) -> ProcessResult:
        match argv:
            case ("pwd", "-P"):
                return _finished(f"{WORK_DIR}\n")
            case ("readlink", "-f", path):
                return _finished(f"{path}\n")
            case ("realpath", "-zm", *paths):
                return _finished("".join(f"{path}\0" for path in paths))
        return _finished("hello world")

    sandbox = create_autospec(AsyncSandbox, instance=True)
    sandbox.id = SANDBOX_ID
    sandbox.state = "started"
    sandbox.exec.side_effect = run
    sandbox.fs = create_autospec(AsyncFileSystemService, instance=True)
    sandbox.fs.read_bytes.return_value = b"file content"
    return sandbox


@pytest.fixture
def client(sandbox: MagicMock) -> Iterator[MagicMock]:
    """The v2 client that a provider gets while a test runs."""
    client = create_autospec(AsyncDaytonaV2, instance=True)
    client.create.return_value = sandbox
    client.images = create_autospec(AsyncImagesService, instance=True)
    client.images.build.return_value = _image("building")
    client.images.get.return_value = _image("ready")
    root = MagicMock(v2=client, close=AsyncMock())
    client.root_close = root.close
    with patch.object(backend, "AsyncDaytona", return_value=root):
        yield client


@pytest.mark.daytona
class TestSandboxLifecycle:
    """Creating the sandbox, and leaving none behind."""

    async def test_create_and_cleanup(self, client: MagicMock) -> None:
        """The lifetime is explicit, and the sandbox and the client are gone afterwards."""
        provider = DaytonaCodeExecToolProvider(timeout=900, create_timeout=120)

        async with provider:
            assert provider.output_source_roots() == (OutputSourceRoot(path=WORK_DIR),)

        client.create.assert_awaited_once()
        assert client.create.await_args.args == (None,)
        options = client.create.await_args.kwargs
        assert options["lifecycle_policy"] == {
            "timeout_seconds": 900,
            "on_timeout": "delete",
            "idle_expiry_seconds": DISABLED,
        }
        assert options["create_timeout_seconds"] == 120
        assert options["wait_seconds"] > 120
        client.delete.assert_awaited_once_with(SANDBOX_ID)
        client.root_close.assert_awaited_once()
        assert provider.output_source_roots() == ()

    async def test_sandbox_kwargs(self, client: MagicMock) -> None:
        """Extra options reach the create, but cannot replace the lifetime."""
        idle = {"idle_expiry_seconds": 300, "on_idle_timeout": "delete"}
        provider = DaytonaCodeExecToolProvider(
            timeout=900,
            sandbox_kwargs={"env": {"A": "1"}, "lifecycle_policy": {**idle, "timeout_seconds": 5}},
        )

        async with provider:
            pass

        options = client.create.await_args.kwargs
        assert options["env"] == {"A": "1"}
        assert options["lifecycle_policy"] == {**idle, "timeout_seconds": 900, "on_timeout": "delete"}

    @pytest.mark.parametrize("image", ["my-image", "img_123"])
    async def test_image_in_the_project(self, client: MagicMock, image: str) -> None:
        """The name or id of an existing image is used as it is."""
        async with DaytonaCodeExecToolProvider(image=image):
            pass

        client.images.build.assert_not_called()
        assert client.create.await_args.args == (image,)

    @pytest.mark.parametrize("image", ["python:3.12-slim", ImageBuilder.from_dockerfile("FROM python:3.12-slim")])
    async def test_image_to_pull_or_build(self, client: MagicMock, image: str | ImageBuilder) -> None:
        """A registry reference or a Dockerfile becomes an image first, in the sandbox's region."""
        provider = DaytonaCodeExecToolProvider(image=image, create_timeout=60, sandbox_kwargs={"region": "eu"})

        async with provider:
            pass

        builder = client.images.build.await_args.args[0]
        assert builder.to_dockerfile() == "FROM python:3.12-slim\n"
        assert client.images.build.await_args.kwargs["region"] == "eu"
        assert client.images.build.await_args.kwargs["create_timeout_seconds"] == 60
        assert client.create.await_args.args == ("img_built",)

    @pytest.mark.parametrize(
        ("outcome", "error", "message"),
        [
            ({"return_value": _image("failed", "exit code: 7")}, RuntimeError, "exit code: 7"),
            ({"side_effect": RequestTimeoutError("not ready")}, TimeoutError, "raise `create_timeout`"),
        ],
    )
    async def test_image_that_does_not_get_ready(
        self, client: MagicMock, outcome: dict, error: type[Exception], message: str
    ) -> None:
        """Without an image, no sandbox is created."""
        client.images.get.configure_mock(**outcome)

        with pytest.raises(error, match=message):
            await DaytonaCodeExecToolProvider(image="python:3.12-slim").__aenter__()

        client.create.assert_not_called()
        client.root_close.assert_awaited_once()

    async def test_queue_timeout(self, client: MagicMock) -> None:
        """A create that got no capacity fails clearly, is not retried, and is deleted."""
        client.create.side_effect = QueueTimeoutError(SANDBOX_ID, "error", operation="create")

        with pytest.raises(QueueTimeoutError, match="timed out in the queue") as error:
            await DaytonaCodeExecToolProvider(create_timeout=60).__aenter__()

        assert "60 seconds" in error.value.__notes__[0]
        client.create.assert_awaited_once()
        client.delete.assert_awaited_once_with(SANDBOX_ID)
        client.root_close.assert_awaited_once()

    @pytest.mark.parametrize(
        ("state", "error"), [("queued", QueueTimeoutError), ("starting", SandboxTerminalStateError)]
    )
    async def test_sandbox_that_is_still_not_started(
        self, client: MagicMock, sandbox: MagicMock, state: str, error: type[Exception]
    ) -> None:
        """The SDK can return a sandbox that has not started. It is deleted, so it cannot start later."""
        sandbox.state = state

        with pytest.raises(SandboxTerminalStateError) as raised:
            await DaytonaCodeExecToolProvider().__aenter__()

        assert type(raised.value) is error
        client.delete.assert_awaited_once_with(SANDBOX_ID)

    async def test_refused_create(self, client: MagicMock) -> None:
        """Nothing exists after a refusal, so there is nothing to look up, delete or retry."""
        client.create.side_effect = LimitExceededError("limit reached")

        with pytest.raises(LimitExceededError):
            await DaytonaCodeExecToolProvider().__aenter__()

        client.create.assert_awaited_once()
        client.delete.assert_not_called()

    async def test_lost_create_response(self, client: MagicMock, sandbox: MagicMock) -> None:
        """If the response is lost, the same idempotency key finds the sandbox, which is deleted."""
        client.create.side_effect = [SandboxCreateConnectionError("key", "connection reset"), sandbox]

        with pytest.raises(SandboxCreateConnectionError):
            await DaytonaCodeExecToolProvider().__aenter__()

        first, second = (call.kwargs for call in client.create.await_args_list)
        assert second == {**first, "wait_seconds": 0}
        client.delete.assert_awaited_once_with(SANDBOX_ID)

    @pytest.mark.parametrize("phase", ["create", "session"])
    @pytest.mark.parametrize("kind", ["task", "scope"])
    async def test_cancellation(self, client: MagicMock, sandbox: MagicMock, phase: str, kind: str) -> None:
        """No sandbox is left when the task or an anyio scope around the provider is cancelled."""
        deleted: list[str] = []
        cancel: Callable[[], object] = MagicMock()

        async def create(*_: object, wait_seconds: int, **__: object) -> MagicMock:
            if phase == "create" and wait_seconds:
                cancel()
                await anyio.sleep(60)
            return sandbox

        async def delete(sandbox_id: str) -> None:
            await anyio.sleep(0.01)  # An anyio scope cancels every wait inside it, unless it is shielded
            deleted.append(sandbox_id)

        async def session() -> None:
            nonlocal cancel
            with anyio.CancelScope() as scope:
                task = asyncio.current_task()
                assert task is not None
                cancel = scope.cancel if kind == "scope" else task.cancel
                async with DaytonaCodeExecToolProvider():
                    cancel()
                    await anyio.sleep(60)

        client.create.side_effect = create
        client.delete.side_effect = delete
        await asyncio.gather(asyncio.ensure_future(session()), return_exceptions=True)

        assert deleted == [SANDBOX_ID]
        client.root_close.assert_awaited_once()

    async def test_each_session_uses_a_new_idempotency_key(self, client: MagicMock) -> None:
        """Daytona returns a failed sandbox again for the key that created it."""
        provider = DaytonaCodeExecToolProvider()
        for _ in range(2):
            async with provider:
                pass

        assert len({call.kwargs["idempotency_key"] for call in client.create.await_args_list}) == 2

    async def test_failure_after_the_create(self, client: MagicMock, sandbox: MagicMock) -> None:
        """The sandbox is deleted if entering fails once it runs."""
        sandbox.exec.side_effect = InternalServerError("the sandbox could not be reached")

        with pytest.raises(InternalServerError):
            await DaytonaCodeExecToolProvider().__aenter__()

        client.delete.assert_awaited_once_with(SANDBOX_ID)

    async def test_failed_delete_does_not_hide_the_result(
        self, client: MagicMock, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A sandbox that cannot be deleted is reported by id. It still ends with its lifetime."""
        client.delete.side_effect = InternalServerError("try later")

        async with DaytonaCodeExecToolProvider():
            pass

        assert SANDBOX_ID in caplog.text
        client.root_close.assert_awaited_once()

    @pytest.mark.parametrize("installed", [None, ModuleType("daytona.v2")], ids=["missing", "too old"])
    def test_unsupported_sdk(self, installed: ModuleType | None) -> None:
        """Both a missing SDK and one without the 2.20 names say which version is needed."""
        name = "stirrup.tools.code_backends.daytona"
        with patch.dict(sys.modules, {"daytona.v2": installed}):
            del sys.modules[name]
            with pytest.raises(ImportError, match=r"daytona>=2\.20,<3"):
                importlib.import_module(name)


@pytest.mark.daytona
@pytest.mark.usefixtures("client")
class TestCommands:
    """Running commands."""

    async def test_run_command(self, sandbox: MagicMock) -> None:
        """A command runs through the shell, and the sandbox enforces its timeout."""
        provider = DaytonaCodeExecToolProvider(shell_timeout=30)
        async with provider:
            result = await provider.run_command("echo 'hello world' | cat")

        assert (result.exit_code, result.stdout, result.error_kind) == (0, "hello world", None)
        assert sandbox.exec.await_args.args == ("echo 'hello world' | cat",)
        options = sandbox.exec.await_args.kwargs
        assert options["argv"] is None
        assert options["execution_timeout"] == 30
        assert options["timeout"] > 30

    @pytest.mark.parametrize(
        ("result", "exit_code", "error_kind", "stderr"),
        [
            ({"reason": "exited", "exit_code": 3}, 3, None, "err"),
            ({"reason": "signaled", "signal": "KILL"}, 137, None, "err"),
            ({"reason": "timed_out", "signal": "KILL"}, 124, "timeout", "err\nCommand timed out after 5 seconds"),
            ({"reason": "lost"}, 1, "execution_error", "err\nThe command ended without an exit code (lost)"),
        ],
    )
    async def test_how_a_command_can_end(
        self, sandbox: MagicMock, result: dict, exit_code: int, error_kind: str | None, stderr: str
    ) -> None:
        """Output is kept in every case."""
        provider = DaytonaCodeExecToolProvider()
        async with provider:
            sandbox.exec.side_effect = [ProcessResult(process_id="p_1", stdout="out", stderr="err", **result)]
            outcome = await provider.run_command("make", timeout=5)

        assert (outcome.exit_code, outcome.error_kind) == (exit_code, error_kind)
        assert (outcome.stdout, outcome.stderr) == ("out", stderr)

    @pytest.mark.parametrize(
        ("error", "error_kind", "stderr"),
        [
            (ProcessStartFailedError("spawn failed"), "execution_error", "spawn failed"),
            (InternalServerError("the sandbox could not be reached"), "execution_error", "could not be reached"),
            (NotFoundError("unknown sandbox", code="NOT_FOUND"), "sandbox_not_found", "Its lifetime was 600 seconds"),
        ],
    )
    async def test_sdk_errors_are_results(
        self, sandbox: MagicMock, error: Exception, error_kind: str, stderr: str
    ) -> None:
        """An error while running a command does not end the agent's run."""
        provider = DaytonaCodeExecToolProvider(timeout=600)
        async with provider:
            sandbox.exec.side_effect = error
            result = await provider.run_command("ls")

        assert result.exit_code != 0
        assert result.error_kind == error_kind
        assert stderr in result.stderr

    async def test_allowlist(self, sandbox: MagicMock) -> None:
        """Allowed commands run as the parsed argv, without a shell. Others never reach the sandbox."""
        provider = DaytonaCodeExecToolProvider(allowed_commands=[r"^echo"])
        async with provider:
            await provider.run_command("echo '$(whoami)' it\\'s")
            assert sandbox.exec.await_args.args == (None,)
            assert sandbox.exec.await_args.kwargs["argv"] == ["echo", "$(whoami)", "it's"]

            sandbox.exec.reset_mock()
            result = await provider.run_command("rm -rf /")
            assert result.error_kind == "command_not_allowed"
            sandbox.exec.assert_not_called()

    async def test_not_started(self) -> None:
        """Using the provider outside its context is an error."""
        with pytest.raises(RuntimeError, match="not started"):
            await DaytonaCodeExecToolProvider().run_command("ls")


@pytest.mark.daytona
@pytest.mark.usefixtures("client")
class TestFiles:
    """Moving files in both directions."""

    @pytest.mark.parametrize(
        ("path", "absolute"),
        [("a/b.txt", "/root/a/b.txt"), ("/srv/b.txt", "/srv/b.txt"), ("a/../b.txt", "/root/b.txt")],
    )
    async def test_paths(self, sandbox: MagicMock, path: str, absolute: str) -> None:
        """Daytona takes only absolute paths, while the agent also uses relative ones."""
        provider = DaytonaCodeExecToolProvider()
        async with provider:
            assert await provider.read_file_bytes(path) == b"file content"
            await provider.write_file_bytes(path, b"x")

        sandbox.fs.read_bytes.assert_awaited_once_with(absolute)
        sandbox.fs.write_bytes.assert_awaited_once_with(absolute, b"x")

    @pytest.mark.parametrize(
        ("error", "expected"),
        [
            (DaytonaFileNotFoundError("no such file"), FileNotFoundError),
            (InvalidFilePathError("not a regular file"), ValueError),
        ],
    )
    async def test_unreadable_files(self, sandbox: MagicMock, error: Exception, expected: type[Exception]) -> None:
        """Errors have the types that callers of a provider handle."""
        provider = DaytonaCodeExecToolProvider()
        async with provider:
            sandbox.fs.read_bytes.side_effect = error
            with pytest.raises(expected, match="nope"):
                await provider.read_file_bytes("nope")

    async def test_file_checks(self, sandbox: MagicMock) -> None:
        """A path is tested in the sandbox, which follows symlinks. Nothing exists once it is gone."""
        provider = DaytonaCodeExecToolProvider(allowed_commands=[r"^echo"])
        async with provider:
            assert await provider.file_exists("a.txt")
            assert sandbox.exec.await_args.kwargs["argv"] == ("test", "-f", "/root/a.txt")
            assert await provider.is_directory("data")
            assert sandbox.exec.await_args.kwargs["argv"] == ("test", "-d", "/root/data")

            sandbox.exec.side_effect = [_finished(exit_code=1)]
            assert not await provider.file_exists("nope")
            sandbox.exec.side_effect = NotFoundError("unknown sandbox", code="NOT_FOUND")
            assert not await provider.file_exists("a.txt")

    async def test_list_files(self, sandbox: MagicMock) -> None:
        """Files are listed relative to the directory, whatever characters their names have."""
        provider = DaytonaCodeExecToolProvider()
        async with provider:
            sandbox.exec.side_effect = [
                _finished("/root/data/a b.txt\0/root/data/sub/new\nline\0"),
                _finished(exit_code=1),
            ]
            assert await provider.list_files("data") == ["a b.txt", "sub/new\nline"]
            assert await provider.list_files("nope") == []

    async def test_save_output_files(self, sandbox: MagicMock, temp_output_dir: Path) -> None:
        """Files inside the working directory are saved. A symlink out of it is refused."""
        provider = DaytonaCodeExecToolProvider()
        async with provider:
            saved = await provider.save_output_files(["/root/out/a.txt"], temp_output_dir)
            assert not saved.failed
            assert (temp_output_dir / "out/a.txt").read_bytes() == b"file content"

            sandbox.exec.side_effect = [_finished("/etc/passwd\n"), _finished(exit_code=1)]
            saved = await provider.save_output_files(["leak.txt", "unreadable.txt"], temp_output_dir)
            assert "outside Daytona execution root" in saved.failed["leak.txt"]
            assert "Could not resolve" in saved.failed["unreadable.txt"]
            assert not saved.saved

    async def test_output_destination_identity(self, sandbox: MagicMock) -> None:
        """A destination in this sandbox must stay inside the output directory, symlinks resolved."""
        provider = DaytonaCodeExecToolProvider()
        async with provider:
            assert await provider.output_destination_identity("out/a.txt", "out") == "/root/out/a.txt"

            sandbox.exec.side_effect = [
                _finished("/root/out\0/tmp/a.txt\0"),
                _finished(stderr="no realpath", exit_code=1),
            ]
            with pytest.raises(ValueError, match="escapes output directory"):
                await provider.output_destination_identity("out/evil/a.txt", "out")
            with pytest.raises(ValueError, match="no realpath"):
                await provider.output_destination_identity("out/a.txt", "out")

    async def test_upload_files(self, sandbox: MagicMock, sample_file: Path, sample_dir: Path) -> None:
        """Files keep their name and directories their structure."""
        provider = DaytonaCodeExecToolProvider()
        async with provider:
            result = await provider.upload_files(sample_file, sample_dir)
            assert {file.dest_path for file in result.uploaded} == {
                "/root/sample.txt",
                "/root/sample_dir/file1.txt",
                "/root/sample_dir/file2.txt",
                "/root/sample_dir/subdir/file3.txt",
            }
            assert not result.failed
            sandbox.fs.upload_file.assert_any_await(sample_file, "/root/sample.txt")

            # A relative dest_dir, which is how Agent uploads skills
            result = await provider.upload_files(sample_dir, dest_dir="skills")
            assert "/root/skills/subdir/file3.txt" in {file.dest_path for file in result.uploaded}

    async def test_upload_failures(self, sandbox: MagicMock, sample_file: Path, sample_dir: Path) -> None:
        """A file that fails is reported, and the others are still uploaded."""
        provider = DaytonaCodeExecToolProvider()
        async with provider:
            sandbox.fs.upload_file.side_effect = [InternalServerError("try later"), None, None, None]
            result = await provider.upload_files(sample_file, sample_dir, sample_dir / "missing")

        assert len(result.uploaded) == 3
        assert result.failed == {
            str(sample_file): "try later",
            str(sample_dir / "missing"): "File or directory does not exist",
        }

    async def test_view_image_that_is_not_an_image(self) -> None:
        """The view_image tool turns a ValueError into a message for the model."""
        provider = DaytonaCodeExecToolProvider()
        async with provider:
            with pytest.raises(ValueError, match="corrupt/unsupported image"):
                await provider.view_image("notes.png")
