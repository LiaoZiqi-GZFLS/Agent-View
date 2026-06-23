"""Initialize or refresh CONTROLLER.md for the current project.

Analyzes the working directory and generates a starter CONTROLLER.md. If one
already exists, it detects recent changes (via git diff or file mtimes) and uses
the configured LLM to decide whether the document needs incremental improvement.
"""
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List

from agent_controller.code.files import CodeFiles
from agent_controller.config import settings
from agent_controller.skills.base import Skill, SkillResult


CONTROLLER_MD_HEADER = "# CONTROLLER.md\n\nThis file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.\n"

_TRACKED_PATTERNS = [
    "README.md",
    "README*.md",
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "requirements.txt",
    "requirements*.txt",
    "src/**/*.py",
    "tests/**/*.py",
    "docs/**/*.md",
]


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


def _build_project_summary(files: CodeFiles) -> str:
    """Collect a concise summary of the project for the LLM prompt."""
    readme = _read_text_file(files, "README.md")
    pyproject = _read_text_file(files, "pyproject.toml")

    description = _extract_first_paragraph(readme)
    if not description:
        description = "A Python project."

    install_cmd = "pip install -e ."
    if Path(files._resolve("setup.py")).exists():
        install_cmd = "pip install -e ."
    elif Path(files._resolve("requirements.txt")).exists():
        install_cmd = "pip install -r requirements.txt"

    test_cmd = _discover_test_command(files)

    src_dir = Path(files._resolve("src"))
    modules = _scan_source_modules(src_dir)

    lines = [
        f"Description: {description}",
        f"Install: {install_cmd}",
        f"Tests: {test_cmd}",
    ]
    if modules:
        lines.append(f"Modules: {', '.join(modules)}")
    return "\n".join(lines)


def _build_controller_md(files: CodeFiles) -> str:
    """Generate a starter CONTROLLER.md from discovered project files."""
    readme = _read_text_file(files, "README.md")

    description = _extract_first_paragraph(readme)
    if not description:
        description = "A Python project."

    install_cmd = "pip install -e ."
    if Path(files._resolve("setup.py")).exists():
        install_cmd = "pip install -e ."
    elif Path(files._resolve("requirements.txt")).exists():
        install_cmd = "pip install -r requirements.txt"

    test_cmd = _discover_test_command(files)

    src_dir = Path(files._resolve("src"))
    modules = _scan_source_modules(src_dir)

    lines = [CONTROLLER_MD_HEADER]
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


def _summarize_diff(diff_text: str, max_lines: int = 60) -> str:
    """Return a concise version of a git diff for prompt context."""
    lines = diff_text.splitlines()
    # Keep only file headers and +/- lines, drop long hunks of unchanged context.
    summary: List[str] = []
    for line in lines:
        if line.startswith("diff --git") or line.startswith("--- ") or line.startswith("+++ "):
            summary.append(line)
        elif line.startswith("+") or line.startswith("-"):
            summary.append(line)
        if len(summary) >= max_lines:
            summary.append("... (truncated)")
            break
    return "\n".join(summary)


def _detect_changes(files: CodeFiles, output_path: str) -> str:
    """Detect recent project changes relative to the existing guide file.

    First tries ``git diff HEAD``. If git is unavailable or fails, falls back to
    comparing file modification times against the guide file.
    Returns a human-readable summary, or an empty string if nothing changed.
    """
    target = files._resolve(output_path)
    working_dir = files.working_dir

    # 1. Try git diff
    try:
        result = subprocess.run(
            ["git", "diff", "HEAD", "--", *_TRACKED_PATTERNS],
            cwd=str(working_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        if result.returncode == 0:
            diff = result.stdout.strip()
            if diff:
                return f"Git diff since last commit:\n{_summarize_diff(diff)}"
            return ""
    except Exception:  # noqa: BLE001 - fallback to mtime
        pass

    # 2. Fallback to mtime comparison
    if not target.exists():
        return ""
    doc_mtime = target.stat().st_mtime
    changed: List[str] = []
    for pattern in _TRACKED_PATTERNS:
        for p in working_dir.glob(pattern):
            if p.is_file() and p.stat().st_mtime > doc_mtime:
                rel = p.relative_to(working_dir).as_posix()
                if rel not in changed:
                    changed.append(rel)
            if len(changed) >= 20:
                break
        if len(changed) >= 20:
            break
    if changed:
        return "Files modified more recently than CONTROLLER.md:\n- " + "\n- ".join(changed)
    return ""


def _improve_controller_md(existing_text: str, changes: str, project_summary: str) -> str:
    """Ask the configured LLM whether CONTROLLER.md needs improvement.

    Returns the improved markdown if an update is needed, or an empty string if
    the LLM decides no update is necessary.
    """
    if not settings.llm_api_key:
        raise RuntimeError("LLM_API_KEY is not configured; cannot improve CONTROLLER.md incrementally")

    # Lazy import to avoid heavy dependencies at module load time.
    from smolagents import LiteLLMModel

    model = LiteLLMModel(
        model_id=settings.llm_model,
        api_key=settings.llm_api_key or None,
        api_base=settings.llm_base_url or None,
    )

    prompt = f"""You are maintaining a project guide file named CONTROLLER.md.
Review the EXISTING document and the RECENT CHANGES below.
If the document already accurately reflects the changes, reply with exactly:
NO_UPDATE_NEEDED

Otherwise, output the complete improved CONTROLLER.md content (do not truncate).
Make only targeted improvements: update descriptions, commands, or architecture
sections that are affected by the recent changes. Preserve the rest.

EXISTING CONTROLLER.md:
{existing_text}

RECENT CHANGES:
{changes}

PROJECT SUMMARY:
{project_summary}
"""
    messages = [{"role": "user", "content": prompt}]
    try:
        response = model(messages)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"LLM call failed: {exc}") from exc

    # smolagents LiteLLMModel returns a ChatMessage object.
    if hasattr(response, "content"):
        text = str(response.content).strip()
    elif isinstance(response, str):
        text = response.strip()
    else:
        text = str(response).strip()
    if text.startswith("NO_UPDATE_NEEDED"):
        return ""
    # Basic sanity check: require a markdown header.
    if not text.startswith("#"):
        raise RuntimeError("LLM response did not contain valid markdown; use overwrite=true to regenerate")
    return text


class InitSkill(Skill):
    name = "init"
    description = (
        "Analyze the current codebase and generate or refresh CONTROLLER.md "
        "so future Claude Code instances can work with it effectively. "
        "If CONTROLLER.md already exists, recent changes are detected and the "
        "configured LLM is asked whether the document needs incremental improvement."
    )
    parameters = {
        "type": "object",
        "properties": {
            "output_path": {
                "type": "string",
                "description": "Path for the generated CONTROLLER.md file",
                "default": "CONTROLLER.md",
            },
            "overwrite": {
                "type": "boolean",
                "description": "If true, regenerate the file from scratch instead of incrementally improving it",
                "default": False,
            },
        },
    }

    def run(self, args: Dict[str, Any]) -> SkillResult:
        output_path = args.get("output_path", "CONTROLLER.md")
        overwrite = bool(args.get("overwrite", False))
        files = CodeFiles()

        try:
            target = files._resolve(output_path)
        except PermissionError as exc:
            return SkillResult(success=False, output=str(exc))

        if target.exists() and not overwrite:
            existing_text = _read_text_file(files, output_path)
            changes = _detect_changes(files, output_path)
            if not changes:
                return SkillResult(
                    success=True,
                    output=f"No recent changes detected relative to '{output_path}'. Document is up to date.",
                )

            project_summary = _build_project_summary(files)
            try:
                improved = _improve_controller_md(existing_text, changes, project_summary)
            except RuntimeError as exc:
                return SkillResult(
                    success=False,
                    output=(
                        f"Detected changes but could not improve '{output_path}' incrementally: {exc}\n"
                        "Set overwrite=true to regenerate from scratch."
                    ),
                )
            if not improved:
                return SkillResult(
                    success=True,
                    output=f"Detected changes, but the LLM decided '{output_path}' does not need updating.",
                )

            result = files.write_file(output_path, improved, mode="overwrite")
            if result.startswith("Error"):
                return SkillResult(success=False, output=result)
            return SkillResult(
                success=True,
                output=f"Incrementally improved {output_path} ({len(improved)} chars).\n{result}",
            )

        content = _build_controller_md(files)
        result = files.write_file(output_path, content, mode="overwrite")
        if result.startswith("Error"):
            return SkillResult(success=False, output=result)
        return SkillResult(success=True, output=f"Generated {output_path} ({len(content)} chars).\n{result}")
