#!/usr/bin/env python
"""Bootstrap isolated virtualenvs for Agent-Controller peripheral services."""
import argparse
import sys

from agent_controller.services.utils import ensure_service_venv


SERVICE_EXTRAS = {
    "perception_ocr": "ocr-cpu",
    "perception_detect": "detect",
    "vision": "vision",
}


def main():
    parser = argparse.ArgumentParser(description="Bootstrap service venvs")
    parser.add_argument(
        "--service",
        choices=list(SERVICE_EXTRAS),
        help="Bootstrap a single service",
    )
    parser.add_argument(
        "--extras",
        default="",
        help="Override pip extras to install (default is service-specific)",
    )
    args = parser.parse_args()

    services = {args.service: SERVICE_EXTRAS[args.service]} if args.service else SERVICE_EXTRAS
    for name, default_extras in services.items():
        print(f"Bootstrapping env for {name}...")
        extras = args.extras if args.extras else default_extras
        python = ensure_service_venv(name, extras=extras)
        print(f"  -> {python}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
