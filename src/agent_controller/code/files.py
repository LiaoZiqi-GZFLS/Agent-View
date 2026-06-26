"""File read/write/list operations scoped to a working directory."""
from pathlib import Path
from typing import List
import shutil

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

    def copy_path(self, src: str, dst: str) -> str:
        try:
            s = self._resolve(src)
            d = self._resolve(dst)
            if not s.exists():
                return f"Error: source '{src}' not found"
            d.parent.mkdir(parents=True, exist_ok=True)
            if s.is_dir():
                shutil.copytree(s, d)
            else:
                shutil.copy2(s, d)
            return f"Copied '{src}' -> '{dst}'"
        except PermissionError as e:
            return f"Error: {e}"
        except Exception as e:  # noqa: BLE001
            return f"Error copying '{src}': {e}"

    def move_path(self, src: str, dst: str) -> str:
        try:
            s = self._resolve(src)
            d = self._resolve(dst)
            if not s.exists():
                return f"Error: source '{src}' not found"
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(s), str(d))
            return f"Moved '{src}' -> '{dst}'"
        except PermissionError as e:
            return f"Error: {e}"
        except Exception as e:  # noqa: BLE001
            return f"Error moving '{src}': {e}"

    def delete_path(self, path: str, recursive: bool = False) -> str:
        """Delete a file, or a directory (``recursive=True`` ⇒ ``rmtree``).

        Security: this library method is NOT self-gating. ``recursive=True`` can
        wipe an entire subtree, so callers exposing it to an LLM/agent must gate
        it behind confirmation first — ``FileSystemTool`` does this via
        ``require_confirm``. Do not call recursively from un-gated contexts.
        """
        try:
            target = self._resolve(path)
            if not target.exists():
                return f"Error: '{path}' not found"
            if target.is_dir():
                if recursive:
                    shutil.rmtree(target)
                else:
                    target.rmdir()
            else:
                target.unlink()
            return f"Deleted '{path}'"
        except PermissionError as e:
            return f"Error: {e}"
        except Exception as e:  # noqa: BLE001
            return f"Error deleting '{path}': {e}"

    def search(self, pattern: str, path: str = ".") -> str:
        try:
            target = self._resolve(path)
            if not target.is_dir():
                return f"Error: '{path}' is not a directory"
            hits = []
            for p in target.rglob(pattern):
                hits.append(p.relative_to(self.working_dir).as_posix())
            hits.sort()
            return "\n".join(hits) if hits else f"(no match for '{pattern}')"
        except PermissionError as e:
            return f"Error: {e}"
        except Exception as e:  # noqa: BLE001
            return f"Error searching '{pattern}': {e}"

    def info(self, path: str) -> str:
        try:
            target = self._resolve(path)
            if not target.exists():
                return f"Error: '{path}' not found"
            st = target.stat()
            kind = "dir" if target.is_dir() else "file"
            return f"{path}: type={kind}, size={st.st_size} bytes, mtime={int(st.st_mtime)}"
        except PermissionError as e:
            return f"Error: {e}"
        except Exception as e:  # noqa: BLE001
            return f"Error stat '{path}': {e}"
