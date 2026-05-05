"""Safe just-in-time file-system access tool."""

from __future__ import annotations

from pathlib import Path
import shlex
from typing import Any, Dict, List

from ..base import Tool, ToolParameter
from ..response import ToolResponse


class TerminalTool(Tool):
    """Read-only terminal-like tool scoped to a workspace.

    The implementation intentionally handles common commands in Python instead
    of delegating to a shell. This keeps behavior deterministic across Windows
    and Unix-like environments and prevents shell injection.
    """

    ALLOWED_COMMANDS = {"pwd", "cd", "ls", "dir", "cat", "head", "tail", "grep", "wc", "echo"}
    FORBIDDEN_TOKENS = {";", "&&", "||", "|", ">", "<", "`", "$(", "\n", "\r"}

    def __init__(
        self,
        workspace: str = ".",
        timeout: int = 30,
        max_output_size: int = 1024 * 1024,
        allow_cd: bool = True,
    ):
        super().__init__(
            name="terminal",
            description="Safe read-only terminal tool for just-in-time file and codebase inspection.",
        )
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.current_dir = self.workspace
        self.timeout = timeout
        self.max_output_size = max_output_size
        self.allow_cd = allow_cd

    def run(self, parameters: Dict[str, Any]) -> ToolResponse:
        output = self.execute(parameters.get("command", ""))
        return ToolResponse.success(text=output, data={"output": output, "cwd": str(self.current_dir)})

    def get_parameters(self) -> List[ToolParameter]:
        return [ToolParameter(name="command", type="string", description="Read-only command to execute", required=True)]

    def execute(self, command: str) -> str:
        command = (command or "").strip()
        if not command:
            return "No command provided."
        unsafe = self._unsafe_reason(command)
        if unsafe:
            return unsafe

        try:
            parts = shlex.split(command, posix=True)
        except ValueError as exc:
            return f"Invalid command syntax: {exc}"
        if not parts:
            return "No command provided."

        name = parts[0].lower()
        if name not in self.ALLOWED_COMMANDS:
            return f"Command not allowed: {name}. Allowed commands: {', '.join(sorted(self.ALLOWED_COMMANDS))}"

        try:
            if name == "pwd":
                output = str(self.current_dir)
            elif name == "cd":
                output = self._cd(parts[1] if len(parts) > 1 else ".")
            elif name in {"ls", "dir"}:
                output = self._ls(parts[1] if len(parts) > 1 else ".")
            elif name == "cat":
                output = self._cat(parts[1:])
            elif name == "head":
                output = self._head_tail(parts[1:], head=True)
            elif name == "tail":
                output = self._head_tail(parts[1:], head=False)
            elif name == "grep":
                output = self._grep(parts[1:])
            elif name == "wc":
                output = self._wc(parts[1:])
            elif name == "echo":
                output = " ".join(parts[1:])
            else:  # pragma: no cover - guarded by whitelist
                output = f"Command not implemented: {name}"
        except Exception as exc:
            output = f"Command failed: {exc}"

        return self._truncate(output)

    def _unsafe_reason(self, command: str) -> str:
        for token in self.FORBIDDEN_TOKENS:
            if token in command:
                return f"Command not allowed: shell operator {token!r} is disabled."
        return ""

    def _cd(self, target: str) -> str:
        if not self.allow_cd:
            return "cd is disabled."
        path = self._resolve(target)
        if not path.exists():
            return f"Directory does not exist: {path}"
        if not path.is_dir():
            return f"Not a directory: {path}"
        self.current_dir = path
        return f"Changed directory to {self.current_dir}"

    def _ls(self, target: str) -> str:
        path = self._resolve(target)
        if not path.exists():
            return f"Path does not exist: {path}"
        if path.is_file():
            return path.name
        entries = []
        for item in sorted(path.iterdir(), key=lambda entry: (not entry.is_dir(), entry.name.lower())):
            suffix = "/" if item.is_dir() else ""
            entries.append(f"{item.name}{suffix}")
        return "\n".join(entries)

    def _cat(self, targets: List[str]) -> str:
        if not targets:
            return "cat requires a file path."
        outputs = []
        for target in targets:
            path = self._resolve(target)
            if not path.exists():
                outputs.append(f"Path does not exist: {path}")
                continue
            if not path.is_file():
                outputs.append(f"Not a file: {path}")
                continue
            outputs.append(path.read_text(encoding="utf-8", errors="replace"))
        return "\n".join(outputs)

    def _head_tail(self, args: List[str], head: bool) -> str:
        count = 10
        paths = []
        i = 0
        while i < len(args):
            if args[i] == "-n" and i + 1 < len(args):
                count = max(0, int(args[i + 1]))
                i += 2
                continue
            paths.append(args[i])
            i += 1
        if not paths:
            return "head/tail requires a file path."
        path = self._resolve(paths[0])
        if not path.is_file():
            return f"Not a file: {path}"
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        selected = lines[:count] if head else lines[-count:]
        return "\n".join(selected)

    def _grep(self, args: List[str]) -> str:
        if len(args) < 2:
            return "grep requires a pattern and file path."
        pattern = args[0]
        outputs: List[str] = []
        for target in args[1:]:
            path = self._resolve(target)
            if not path.is_file():
                outputs.append(f"Not a file: {path}")
                continue
            for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if pattern.lower() in line.lower():
                    outputs.append(f"{target}:{lineno}:{line}")
        return "\n".join(outputs) if outputs else ""

    def _wc(self, args: List[str]) -> str:
        paths = [arg for arg in args if not arg.startswith("-")]
        line_only = "-l" in args
        if not paths:
            return "wc requires a file path."
        outputs = []
        for target in paths:
            path = self._resolve(target)
            if not path.is_file():
                outputs.append(f"Not a file: {path}")
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if line_only:
                outputs.append(f"{len(text.splitlines())} {target}")
            else:
                outputs.append(f"{len(text.splitlines())} {len(text.split())} {len(text)} {target}")
        return "\n".join(outputs)

    def _resolve(self, target: str) -> Path:
        raw = Path(target)
        path = raw.resolve() if raw.is_absolute() else (self.current_dir / raw).resolve()
        try:
            path.relative_to(self.workspace)
        except ValueError as exc:
            raise ValueError(f"Path is outside workspace: {path}") from exc
        return path

    def _truncate(self, output: str) -> str:
        if len(output) <= self.max_output_size:
            return output
        return output[: self.max_output_size] + f"\n\n[output truncated at {self.max_output_size} characters]"
