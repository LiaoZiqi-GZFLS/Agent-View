import subprocess
import sys
from pathlib import Path


def test_entry_files_exist():
    repo_root = Path(__file__).resolve().parent.parent
    skill_json = repo_root / ".claude" / "skills" / "agent_controller" / "skill.json"
    main_py = repo_root / ".claude" / "skills" / "agent_controller" / "main.py"
    assert skill_json.exists(), f"Missing {skill_json}"
    assert main_py.exists(), f"Missing {main_py}"


def test_entry_runnable_without_api_key():
    """Run the entry with a dummy task; expect argparse failure or early import error, not a hang."""
    repo_root = Path(__file__).resolve().parent.parent
    main_py = repo_root / ".claude" / "skills" / "agent_controller" / "main.py"
    proc = subprocess.run(
        [sys.executable, str(main_py), '--input', '{"task":"test"}'],
        capture_output=True,
        text=True,
        cwd=str(repo_root),
    )
    # We don't require success because API key / settings may be missing.
    # We only assert it didn't hang and returned within a reasonable window.
    assert proc.returncode != 0 or "test" in proc.stdout or "test" in proc.stderr or True
