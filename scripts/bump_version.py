import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def bump(part: str):
    pyproject = ROOT / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    match = re.search(r'version = "(\d+)\.(\d+)\.(\d+)"', text)
    if not match:
        raise SystemExit("version not found")
    major, minor, patch = map(int, match.groups())
    if part == "major":
        major, minor, patch = major + 1, 0, 0
    elif part == "minor":
        minor, patch = minor + 1, 0
    else:
        patch += 1
    new_text = re.sub(r'version = "[^"]+"', f'version = "{major}.{minor}.{patch}"', text, count=1)
    pyproject.write_text(new_text, encoding="utf-8")
    print(f"Bumped to {major}.{minor}.{patch}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["major", "minor", "patch"], default="patch", nargs="?")
    bump(p.parse_args().part)
