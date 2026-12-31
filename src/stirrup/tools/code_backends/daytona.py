"""Daytona cloud execution environment backend for code execution."""

import asyncio
import logging
import posixpath
import signal
import uuid
from collections.abc import Awaitable, Callable
from functools import partial
from pathlib import Path, PurePosixPath

import anyio
from pydantic import ValidationError

try:
    from daytona import AsyncDaytona, AsyncDaytonaV2Client, DaytonaConfig
    from daytona.v2 import (
        DISABLED,
        AsyncImagesService,
        AsyncSandbox,
        DaytonaError,
        ImageBuilder,
        InvalidFilePathError,
        NotFoundError,
        ProcessResult,
        QueueTimeoutError,  # new in 2.20, the oldest supported version
        RequestTimeoutError,
        SandboxCreateConnectionError,
        SandboxCreateRequestTimeoutError,
        SandboxTerminalStateError,
    )
    from daytona.v2 import FileNotFoundError as DaytonaFileNotFoundError
except ImportError as e:
    raise ImportError(
        "Requires daytona>=2.20,<3, which is not installed or too old. Install with (for example): "
        "`uv pip install stirrup[daytona]` or `uv add stirrup[daytona]`",
    ) from e

from stirrup.constants import SANDBOX_REQUEST_TIMEOUT, SANDBOX_TIMEOUT
from stirrup.core.models import ImageContentBlock, Tool, ToolUseCountMetadata

from .base import (
    SHELL_TIMEOUT,
    CodeExecToolProvider,
    CodeExecutionParams,
    CommandResult,
    OutputSourceRoot,
    UploadedFile,
    UploadFilesResult,
)

logger = logging.getLogger(__name__)

# Seconds to keep waiting after a deadline that Daytona enforces, so that its own report (a
# QueueTimeoutError, or the partial output of a killed command) arrives before we give up.
_CREATE_REPORT_MARGIN = 15
_COMMAND_REPORT_MARGIN = 10


class DaytonaCodeExecToolProvider(CodeExecToolProvider):
    """Daytona cloud code execution tool provider.

    Creates one sandbox on Daytona Cloud (API v2) per session and deletes it at the end. The API key
    is read from the ``DAYTONA_API_KEY`` environment variable unless ``config`` sets one.

    Commands start in the sandbox's default directory: the image's ``WORKDIR``, or the home
    directory. Uploaded files go there, and output files must be inside it.

    Usage with Agent:
        from stirrup.clients.chat_completions_client import ChatCompletionsClient

        provider = DaytonaCodeExecToolProvider(timeout=3600, image="python:3.12-slim")
        client = ChatCompletionsClient(model="gpt-5.6-luna", max_tokens=8_192, context_window_tokens=1_000_000)
        agent = Agent(client=client, name="assistant", tools=[provider])
        async with agent.session() as session:
            await session.run("Run Python code")

    Standalone usage:
        provider = DaytonaCodeExecToolProvider(allowed_commands=[r"^python", r"^pip"])
        async with provider as tool:
            result = await provider.run_command("python script.py")
    """

    def __init__(
        self,
        *,
        timeout: int = SANDBOX_TIMEOUT,
        create_timeout: int = SANDBOX_REQUEST_TIMEOUT,
        image: str | ImageBuilder | None = None,
        config: DaytonaConfig | None = None,
        allowed_commands: list[str] | None = None,
        sandbox_kwargs: dict | None = None,
        shell_timeout: int = SHELL_TIMEOUT,
    ) -> None:
        """Initialize Daytona execution environment configuration.

        Args:
            timeout: Execution environment lifetime in seconds (default: 10 minutes).
                Daytona deletes the sandbox when it ends, even while it is in use,
                so choose a value above the longest run you expect.
            create_timeout: Seconds the sandbox has to start (default: 3 minutes),
                including any wait for free capacity. A sandbox that misses this
                deadline is deleted and entering the provider fails. An ``image``
                that has to be pulled or built first gets the same time for that.
            image: What the sandbox boots from. A registry reference with a tag,
                digest or path (``"python:3.12-slim"``) is pulled and a
                ``daytona.v2.ImageBuilder`` is built, both only on first use. Any
                other string is the name or id of an image in your Daytona project.
                Defaults to Daytona's base image, which has Python and Git.
            config: Optional ``DaytonaConfig``, for example with an ``api_key``.
            allowed_commands: Optional list of regex patterns. When set,
                             commands are matched against the patterns and run
                             without a shell, with literal arguments. When
                             None, all commands are allowed and run through
                             a shell.
            sandbox_kwargs: Additional keyword arguments forwarded to the v2
                            ``create()`` (e.g. ``env={...}``, ``labels={...}``,
                            ``resources=Resources(...)``, ``network_policy={...}``).
                            Values derived from the arguments above take
                            precedence over matching keys here.
            shell_timeout: Per-command wall-clock timeout (seconds) for every
                ``code_exec`` invocation, and the default for direct
                ``run_command`` calls that pass ``timeout=None``. Defaults to
                ``SHELL_TIMEOUT``. Distinct from ``timeout`` above, which is the
                sandbox lifetime.

        """
        super().__init__(allowed_commands=allowed_commands, shell_timeout=shell_timeout)
        self._timeout = timeout
        self._create_timeout = create_timeout
        self._image = image
        self._config = config
        self._sandbox_kwargs = sandbox_kwargs or {}
        self._daytona: AsyncDaytona | None = None
        self._sbx: AsyncSandbox | None = None
        self._work_dir: str | None = None

    async def __aenter__(self) -> Tool[CodeExecutionParams, ToolUseCountMetadata]:
        """Create the Daytona sandbox and return the code_exec tool.

        Raises:
            daytona.v2.QueueTimeoutError: If Daytona had no free capacity within ``create_timeout``.
            RuntimeError: If the image cannot be pulled or built.
            TimeoutError: If the image is not ready within ``create_timeout``.
        """
        self._daytona = AsyncDaytona(self._config)
        try:
            client = self._daytona.v2
            self._sbx = await self._create_sandbox(client, await self._prepare_image(client.images))
            # Physical path, so that it can be compared with the paths readlink and realpath print.
            self._work_dir = (await self._run_trusted("pwd", "-P")).stdout.removesuffix("\n")
        except BaseException:
            await self._cleanup()
            raise

        return self.get_code_exec_tool()

    async def _prepare_image(self, images: AsyncImagesService) -> str | None:
        """Pull or build the configured image and return what to create the sandbox from.

        Daytona reuses an identical pull or build, so only the first session waits for it.
        """
        image = self._image
        # Names of images in Daytona never contain these characters.
        if isinstance(image, str) and any(char in image for char in ":/@"):
            image = ImageBuilder.from_registry(image)
        if not isinstance(image, ImageBuilder):
            return image

        built = await images.build(
            image,
            region=self._sandbox_kwargs.get("region"),
            cpu_arch=self._sandbox_kwargs.get("cpu_arch"),
            create_timeout_seconds=self._create_timeout,
        )
        try:
            built = await images.get(built.id, wait="ready", timeout=self._create_timeout)
        except RequestTimeoutError as exc:
            raise TimeoutError(
                f"Daytona image {built.id} was not ready after {self._create_timeout} seconds. "
                "Daytona keeps building it, so try again later or raise `create_timeout`."
            ) from exc
        if built.status != "ready":
            raise RuntimeError(f"Failed to prepare Daytona image {built.id}: {built.error or built.status}")
        return built.id

    async def _create_sandbox(self, client: AsyncDaytonaV2Client, image: str | None) -> AsyncSandbox:
        """Create a sandbox and wait until it runs. No sandbox is left behind if that fails.

        Without free capacity Daytona queues a create, by default for up to a day. ``create_timeout``
        limits that, and deleting a sandbox that is late keeps it from starting unused.
        """
        create = partial(
            client.create,
            image,
            **{
                **self._sandbox_kwargs,
                "lifecycle_policy": {
                    # Also turns off an idle timeout that the Daytona project may set by default.
                    "idle_expiry_seconds": DISABLED,
                    **self._sandbox_kwargs.get("lifecycle_policy", {}),
                    "timeout_seconds": self._timeout,
                    "on_timeout": "delete",
                },
                "create_timeout_seconds": self._create_timeout,
                "idempotency_key": uuid.uuid4().hex,
            },
        )
        try:
            sandbox = await create(wait_seconds=self._create_timeout + _CREATE_REPORT_MARGIN)
            if sandbox.state != "started":
                error_type = QueueTimeoutError if sandbox.state == "queued" else SandboxTerminalStateError
                raise error_type(sandbox.id, sandbox.state, operation="create")
            return sandbox
        except SandboxTerminalStateError as exc:
            exc.add_note(
                f"It had {self._create_timeout} seconds to start (`create_timeout`), including any wait for capacity."
            )
            await self._delete_sandbox(client, exc.sandbox_id)
            raise
        except (asyncio.CancelledError, SandboxCreateConnectionError, SandboxCreateRequestTimeoutError):
            await self._delete_unanswered_create(client, create)
            raise

    async def _delete_unanswered_create(
        self, client: AsyncDaytonaV2Client, create: Callable[..., Awaitable[AsyncSandbox]]
    ) -> None:
        """Delete the sandbox of a create whose response, and so whose sandbox id, was lost.

        Sent again with the same idempotency key, the create returns that sandbox, not a second one.
        """
        with anyio.CancelScope(shield=True):
            try:
                sandbox_id = (await create(wait_seconds=0)).id
            except SandboxTerminalStateError as exc:
                sandbox_id = exc.sandbox_id
            except DaytonaError as exc:
                logger.warning("Could not check whether an interrupted create left a Daytona sandbox: %s", exc)
                return
            await self._delete_sandbox(client, sandbox_id)

    async def _delete_sandbox(self, client: AsyncDaytonaV2Client, sandbox_id: str) -> None:
        """Delete a sandbox, even while being cancelled. A failure is only logged."""
        with anyio.CancelScope(shield=True):
            try:
                await client.delete(sandbox_id)
            except DaytonaError as exc:
                logger.warning(
                    "Failed to delete Daytona sandbox %s, which ends after %d seconds: %s",
                    sandbox_id,
                    self._timeout,
                    exc,
                )

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        """Cleanup the Daytona execution environment."""
        await self._cleanup()

    async def _cleanup(self) -> None:
        """Delete the sandbox (if any) and close the Daytona client."""
        daytona, sandbox = self._daytona, self._sbx
        self._daytona = self._sbx = self._work_dir = None
        if daytona is None:
            return
        with anyio.CancelScope(shield=True):
            try:
                if sandbox is not None:
                    await self._delete_sandbox(daytona.v2, sandbox.id)
            finally:
                await daytona.close()

    def _require_sandbox(self) -> AsyncSandbox:
        """Return the active sandbox or raise if the environment is not started."""
        if self._sbx is None:
            raise RuntimeError(
                "ExecutionEnvironment not started. Ensure current Agent is equipped with a CodeExecToolProvider."
            )
        return self._sbx

    def _absolute(self, path: str) -> str:
        """Anchor a path at the working directory. Daytona only takes absolute paths without ``..``."""
        if self._work_dir is None:
            raise RuntimeError("ExecutionEnvironment not started.")
        return posixpath.normpath(posixpath.join(self._work_dir, path))

    async def _run_trusted(self, *argv: str) -> ProcessResult:
        """Run an internally built command without a shell. The allowlist does not apply."""
        return await self._require_sandbox().exec(
            argv=argv,
            execution_timeout=self._shell_timeout,
            timeout=self._shell_timeout + _COMMAND_REPORT_MARGIN,
        )

    async def run_command(self, cmd: str, *, timeout: int | None = None) -> CommandResult:
        """Execute command in Daytona execution environment, returning raw CommandResult.

        Args:
            cmd: Shell command to execute.
            timeout: Per-call wall-clock timeout (seconds). If None, falls back
                to ``self._shell_timeout`` set in ``__init__``.
        """
        sandbox = self._require_sandbox()
        if timeout is None:
            timeout = self._shell_timeout

        # With an allowlist, the parsed argv must run directly (no shell).
        argv, rejection = self._prepare_command(cmd)
        if rejection is not None:
            return rejection

        try:
            # `execution_timeout` makes the sandbox kill the command and everything it started.
            # `timeout` only ends our wait, in case the sandbox does not answer.
            result = await sandbox.exec(
                cmd if argv is None else None,
                argv=argv,
                execution_timeout=timeout,
                timeout=timeout + _COMMAND_REPORT_MARGIN,
            )
        except DaytonaError as exc:
            # This code is about the sandbox itself. Others are specific, such as PROCESS_NOT_FOUND.
            if exc.code == "NOT_FOUND":
                logger.warning("Daytona sandbox %s is gone. Its lifetime was %d seconds.", sandbox.id, self._timeout)
                return CommandResult(
                    exit_code=1,
                    stdout="",
                    stderr=f"The sandbox and its files are gone. Its lifetime was {self._timeout} seconds.",
                    error_kind="sandbox_not_found",
                    advice="No more commands can run. Finish with what you have.",
                )
            return CommandResult(exit_code=1, stdout="", stderr=str(exc), error_kind="execution_error")

        if result.reason == "timed_out":
            message = f"Command timed out after {timeout} seconds"
            return CommandResult(
                exit_code=124,
                stdout=result.stdout,
                stderr=f"{result.stderr}\n{message}" if result.stderr else message,
                error_kind="timeout",
            )
        if result.signal is not None:
            # Killed by a signal: report 128 + its number, as a shell does.
            exit_code = 128 + getattr(signal, f"SIG{result.signal}", 0)
        elif result.exit_code is not None:
            exit_code = result.exit_code
        else:
            return CommandResult(
                exit_code=1,
                stdout=result.stdout,
                stderr=f"{result.stderr}\nThe command ended without an exit code ({result.reason})".strip(),
                error_kind="execution_error",
            )
        return CommandResult(exit_code=exit_code, stdout=result.stdout, stderr=result.stderr)

    async def read_file_bytes(self, path: str) -> bytes:
        """Read file content as bytes from the Daytona sandbox.

        Raises:
            RuntimeError: If environment not started.
            FileNotFoundError: If file does not exist.
            ValueError: If path is a directory or another non-regular file.
        """
        sandbox = self._require_sandbox()
        try:
            return await sandbox.fs.read_bytes(self._absolute(path))
        except DaytonaFileNotFoundError as exc:
            raise FileNotFoundError(f"File not found: {path}") from exc
        except InvalidFilePathError as exc:
            raise ValueError(f"Path is not a file: {path}") from exc

    async def write_file_bytes(self, path: str, content: bytes) -> None:
        """Write bytes to a file in the Daytona sandbox, creating parent directories."""
        await self._require_sandbox().fs.write_bytes(self._absolute(path), content)

    async def _test(self, flag: str, path: str) -> bool:
        """Run ``test`` on a path. Unlike Daytona's ``fs.stat``, it follows symlinks."""
        try:
            return (await self._run_trusted("test", flag, self._absolute(path))).exit_code == 0
        except NotFoundError:  # the sandbox is gone, and its files with it
            return False

    async def file_exists(self, path: str) -> bool:
        """Check if a path exists in the Daytona sandbox and is a regular file."""
        return await self._test("-f", path)

    async def is_directory(self, path: str) -> bool:
        """Check if a path exists in the Daytona sandbox and is a directory."""
        return await self._test("-d", path)

    async def list_files(self, path: str) -> list[str]:
        """List all files recursively in a directory within the Daytona sandbox.

        Returns:
            File paths relative to the given path, or an empty list if it is not a directory.
        """
        # The trailing slash follows a symlink to a directory and makes find fail on a file.
        root = posixpath.join(self._absolute(path), "")
        result = await self._run_trusted("find", root, "-type", "f", "-print0")
        return [file.removeprefix(root) for file in result.stdout.split("\0") if file]

    def output_source_roots(self) -> tuple[OutputSourceRoot, ...]:
        """Return absolute execution roots accepted when resolving output paths."""
        return (OutputSourceRoot(path=self._work_dir),) if self._work_dir is not None else ()

    async def resolve_output_source(self, source_path: str) -> str:
        """Resolve symlinks in a Daytona source and require it to be inside the working directory."""
        # `readlink -f` rather than `realpath -e`, which BusyBox (Alpine images) does not have.
        result = await self._run_trusted("readlink", "-f", self._absolute(source_path))
        resolved = PurePosixPath(result.stdout.removesuffix("\n"))
        if result.exit_code != 0:
            raise ValueError(f"Could not resolve Daytona output source: {source_path}")
        if not resolved.is_relative_to(self._absolute("")):
            raise ValueError(f"Daytona output source is outside Daytona execution root: {source_path}")
        return resolved.as_posix()

    async def output_destination_identity(self, destination: str, output_root: Path | str) -> str:
        """Validate a cross-environment destination and return its canonical identity.

        Raises:
            RuntimeError: If the execution environment is not started.
            ValueError: If the destination escapes ``output_root`` or the
                sandbox cannot canonicalize the paths.
        """
        result = await self._run_trusted(
            "realpath", "-zm", self._absolute(str(output_root)), self._absolute(destination)
        )
        if result.exit_code != 0:
            raise ValueError(
                f"Could not resolve cross-environment output destination {destination}: {result.stderr.strip()}"
            )
        resolved_root, resolved_destination = result.stdout.split("\0")[:2]
        if not PurePosixPath(resolved_destination).is_relative_to(resolved_root):
            raise ValueError(f"Output destination escapes output directory: {destination}")
        return resolved_destination

    async def upload_files(
        self,
        *paths: Path | str,
        source_env: "CodeExecToolProvider | None" = None,
        dest_dir: str | None = None,
    ) -> UploadFilesResult:
        """Upload files to the Daytona sandbox.

        When source_env is None (local filesystem), each file is streamed from
        disk. Directories are uploaded recursively, preserving their structure.

        When source_env is provided (cross-environment transfer), files are copied
        using the base class implementation via read/write primitives.

        Args:
            *paths: File or directory paths to upload. If source_env is None, these
                    are local filesystem paths. If source_env is provided, these are
                    paths within source_env.
            source_env: If provided, paths are within source_env. If None, paths are
                        local filesystem paths.
            dest_dir: Destination directory in the sandbox.
                      If None, files are placed in the working directory.

        Returns:
            UploadFilesResult containing lists of uploaded files and any failures.

        """
        sandbox = self._require_sandbox()

        # If source_env is provided, use the base class implementation (cross-env transfer)
        if source_env is not None:
            return await super().upload_files(*paths, source_env=source_env, dest_dir=dest_dir)

        dest_base = self._absolute(dest_dir or "")
        result = UploadFilesResult()

        for path in paths:
            original_name = Path(path).name  # Get name BEFORE resolve
            source = Path(path).resolve()

            if source.is_file():
                files = [(source, original_name)]
            elif source.is_dir():
                # If dest_dir was explicitly provided, copy contents directly to dest_base
                # Otherwise, create a subdirectory with the source's name
                subdirectory = Path() if dest_dir else Path(source.name)
                files = [
                    (file, (subdirectory / file.relative_to(source)).as_posix())
                    for file in source.rglob("*")
                    if file.is_file()
                ]
            else:
                result.failed[str(source)] = "File or directory does not exist"
                logger.warning("Upload source does not exist: %s", source)
                continue

            for file, relative in files:
                dest = posixpath.join(dest_base, relative)
                try:
                    await sandbox.fs.upload_file(file, dest)
                    result.uploaded.append(UploadedFile(source_path=file, dest_path=dest, size=file.stat().st_size))
                    logger.debug("Uploaded file: %s -> %s", file, dest)
                except Exception as exc:
                    result.failed[str(file)] = str(exc)
                    logger.exception("Failed to upload: %s", file)

        return result

    async def view_image(self, path: str) -> ImageContentBlock:
        """Read and return an image file from the Daytona execution environment.

        Raises:
            RuntimeError: If execution environment not started.
            FileNotFoundError: If file does not exist.
            ValueError: If path is a directory or not a valid image.
        """
        file_bytes = await self.read_file_bytes(path)
        try:
            return ImageContentBlock(data=file_bytes)
        except ValidationError as e:
            raise ValueError("You submitted a corrupt/unsupported image file.") from e
