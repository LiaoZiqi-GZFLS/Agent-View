#!/usr/bin/env python
"""Bootstrap isolated virtualenvs for Agent-Controller peripheral services."""
import argparse
import sys
from pathlib import Path

from agent_controller.services.utils import ensure_service_venv


SERVICE_ROOTS = {
    "perception_ocr": Path("src/agent_controller/services/perception_ocr"),
}


def main():
    parser = argparse.ArgumentParser(description="Bootstrap service venvs")
    parser.add_argument(
        "--service",
        choices=list(SERVICE_ROOTS),
        help="Bootstrap a single service",
    )
    parser.add_argument(
        "--extras",
        default="",
        help="pip extras to install, e.g. 'gpu'",
    )
    args = parser.parse_args()

    services = (
        {args.service: SERVICE_ROOTS[args.service]}
        if args.service
        else SERVICE_ROOTS
    )
    for name, root in services.items():
        print(f"Bootstrapping env for {name}...")
        python = ensure_service_venv(name, root.resolve(), extras=args.extras)
        print(f"  -> {python}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
