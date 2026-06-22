"""File read/write/list operations scoped to a working directory."""
from pathlib import Path
from typing import List

from agent_controller.config import settings


class CodeFiles:
    """Read, write, and list files under the configured working directory."""

    def __init__(self, working_dir: str | None = None):
        self.working_dir = Path(working_dir or settings.code_working_dir).resolve()

    def _resolve(self, path: str) -> Path:
        target = (self.working_dir / path).resolve()
        if settings.code_sandbox_mode == "restricted" and not self._is_under(target, self.working_dir):
            raise PermissionError(f"Path '{path}' is outside working directory")
        return target

    @staticmethod
    def _is_under(child: Path, parent: Path) -> bool:
        try:
            child.relative_to(parent)
            return True
        except ValueError:
            return False

    def read_file(self, path: str, offset: int = 0, limit: int = 200) -> str:
        try:
            target = self._resolve(path)
            if not target.exists():
                return f"Error: file '{path}' not found"
            lines = target.read_text(encoding="utf-8").splitlines()
            start = max(0, offset)
            end = min(len(lines), start + limit)
            selected = lines[start:end]
            numbered = [f"{i + 1 + start:4d} | {line}" for i, line in enumerate(selected)]
            return "\n".join(numbered)
        except PermissionError as e:
            return f"Error: {e}"
        except Exception as e:  # noqa: BLE001
            return f"Error reading '{path}': {e}"

    def write_file(self, path: str, content: str, mode: str = "overwrite") -> str:
        try:
            target = self._resolve(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            write_mode = "a" if mode == "append" else "w"
            with open(target, write_mode, encoding="utf-8") as f:
                f.write(content)
            return f"Written to '{path}' ({len(content)} chars, mode={mode})"
        except PermissionError as e:
            return f"Error: {e}"
        except Exception as e:  # noqa: BLE001
            return f"Error writing '{path}': {e}"

    def list_files(self, path: str = ".", pattern: str = "*") -> str:
        try:
            target = self._resolve(path)
            if not target.is_dir():
                return f"Error: '{path}' is not a directory"
            files: List[Path] = []
            for p in target.rglob(pattern):
                if p.is_file():
                    rel = p.relative_to(self.working_dir).as_posix()
                    files.append(rel)
            files.sort()
            return "\n".join(files) if files else f"(no files matching '{pattern}' in '{path}')"
        except PermissionError as e:
            return f"Error: {e}"
        except Exception as e:  # noqa: BLE001
            return f"Error listing '{path}': {e}"
