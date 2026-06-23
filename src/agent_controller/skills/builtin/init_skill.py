"""Initialize or refresh CLAUDE.md for the current project.

Analyzes the working directory and generates a starter CLAUDE.md. If one
already exists, it is preserved unless ``overwrite`` is set to true.
"""
from pathlib import Path
from typing import Any, Dict, List

from agent_controller.code.files import CodeFiles
from agent_controller.skills.base import Skill, SkillResult


CLAUDE_MD_HEADER = "# CLAUDE.md\n\nThis file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.\n"


def _read_text_file(files: CodeFiles, path: str) -> str:
    """Best-effort read of a text file; returns empty string on failure."""
    try:
        resolved = files._resolve(path)
        if not resolved.exists():
            return ""
        return resolved.read_text(encoding="utf-8")
    except Exception:  # noqa: BLE001
        return ""


def _extract_first_paragraph(text: str) -> str:
    """Return the first non-empty paragraph of markdown text."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            return stripped
    return ""


def _scan_source_modules(src_dir: Path) -> List[str]:
    """List top-level Python modules under src/ (or project root if no src/)."""
    modules: List[str] = []
    if src_dir.exists():
        search_root = src_dir
    else:
        search_root = src_dir.parent
    for py_file in sorted(search_root.rglob("*.py")):
        rel = py_file.relative_to(search_root)
        parts = rel.with_suffix("").parts
        if parts[0] == "__pycache__":
            continue
        if parts[-1] == "__init__":
            parts = parts[:-1]
        module = ".".join(parts)
        if module and module not in modules:
            modules.append(module)
    return modules[:30]  # keep the output concise


def _discover_test_command(files: CodeFiles) -> str:
    """Infer a likely test command from project files."""
    if Path(files._resolve("pyproject.toml")).exists():
        return "pytest -q"
    if Path(files._resolve("setup.py")).exists() or Path(files._resolve("setup.cfg")).exists():
        return "pytest -q"
    if Path(files._resolve("tests")).is_dir():
        return "pytest -q"
    return "# no test runner detected"


def _build_claude_md(files: CodeFiles) -> str:
    """Generate a starter CLAUDE.md from discovered project files."""
    readme = _read_text_file(files, "README.md")
    pyproject = _read_text_file(files, "pyproject.toml")

    description = _extract_first_paragraph(readme)
    if not description:
        description = "A Python project."

    install_cmd = "pip install -e ."
    if "setuptools" in pyproject and "pyproject.toml" in pyproject:
        install_cmd = "pip install -e ."
    elif Path(files._resolve("setup.py")).exists():
        install_cmd = "pip install -e ."
    elif Path(files._resolve("requirements.txt")).exists():
        install_cmd = "pip install -r requirements.txt"

    test_cmd = _discover_test_command(files)

    src_dir = Path(files._resolve("src"))
    modules = _scan_source_modules(src_dir)

    lines = [CLAUDE_MD_HEADER]
    lines.append("## What this is\n")
    lines.append(f"{description}\n")
    lines.append("## Commands\n")
    lines.append("```bash")
    lines.append(f"{install_cmd}        # install the package")
    lines.append(f"{test_cmd}            # run tests")
    lines.append("```\n")
    lines.append("## Architecture\n")
    if modules:
        lines.append("Key modules:\n")
        for module in modules:
            lines.append(f"- `{module}`")
        lines.append("")
    else:
        lines.append("Project structure could not be automatically determined.\n")
    lines.append("## Testing notes\n")
    lines.append(f"- Run `{test_cmd}` to execute the test suite.\n")
    return "\n".join(lines)


class InitSkill(Skill):
    name = "init"
    description = (
        "Analyze the current codebase and generate or refresh CLAUDE.md "
        "so future Claude Code instances can work with it effectively."
    )
    parameters = {
        "type": "object",
        "properties": {
            "output_path": {
                "type": "string",
                "description": "Path for the generated CLAUDE.md file",
                "default": "CLAUDE.md",
            },
            "overwrite": {
                "type": "boolean",
                "description": "If true, overwrite an existing CLAUDE.md",
                "default": False,
            },
        },
    }

    def run(self, args: Dict[str, Any]) -> SkillResult:
        output_path = args.get("output_path", "CLAUDE.md")
        overwrite = bool(args.get("overwrite", False))
        files = CodeFiles()

        try:
            target = files._resolve(output_path)
        except PermissionError as exc:
            return SkillResult(success=False, output=str(exc))

        if target.exists() and not overwrite:
            existing = _read_text_file(files, output_path)
            snippet = existing[:500].replace("\n", " ")
            return SkillResult(
                success=False,
                output=(
                    f"'{output_path}' already exists. "
                    f"Set overwrite=true to replace it. Current beginning: {snippet}..."
                ),
            )

        content = _build_claude_md(files)
        result = files.write_file(output_path, content, mode="overwrite")
        if result.startswith("Error"):
            return SkillResult(success=False, output=result)
        return SkillResult(success=True, output=f"Generated {output_path} ({len(content)} chars).\n{result}")
