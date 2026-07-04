import argparse
import re
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]


def _find_version_line(text: str) -> int:
    data = tomllib.loads(text)
    try:
        version = data["project"]["version"]
    except KeyError:
        raise SystemExit("version not found in [project]")
    for i, line in enumerate(text.splitlines(), start=1):
        if not line.lstrip().startswith("version = "):
            continue
        if f'version = "{version}"' in line or f"version = '{version}'" in line:
            return i
    raise SystemExit("version line not found")


def bump(part: str, path: Path | None = None):
    pyproject = path or ROOT / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    line_no = _find_version_line(text)
    lines = text.splitlines(keepends=True)
    line = lines[line_no - 1]

    match = re.search(r'([\'"])(\d+)\.(\d+)\.(\d+)\1', line)
    if not match:
        raise SystemExit(f"version not found on line {line_no}")
    major, minor, patch = map(int, match.group(2, 3, 4))
    if part == "major":
        major, minor, patch = major + 1, 0, 0
    elif part == "minor":
        minor, patch = minor + 1, 0
    else:
        patch += 1

    new_version = f"{major}.{minor}.{patch}"
    new_line = line[: match.start() + 1] + new_version + line[match.end() - 1 :]

    if new_line == line:
        raise SystemExit("version replacement failed")

    lines[line_no - 1] = new_line
    pyproject.write_text("".join(lines), encoding="utf-8")
    print(f"Bumped to {major}.{minor}.{patch}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["major", "minor", "patch"], default="patch", nargs="?")
    bump(p.parse_args().part)
