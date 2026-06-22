import argparse
import json
import os
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Agent-Controller Claude Code skill entrypoint")
    parser.add_argument("--input", required=True, help="JSON-encoded skill arguments")
    args = parser.parse_args()

    params = json.loads(args.input)
    task = params.get("task", "")
    mode = params.get("mode", "desktop")

    # Change cwd to repo root (3 parents up from this script under .claude/skills/agent_controller/)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, "..", "..", ".."))
    os.chdir(repo_root)

    # Add src/ to sys.path so the package is importable without editable install
    src_path = os.path.join(repo_root, "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)

    from agent_controller.cli import create_agent
    from agent_controller.memory.runner import run_task

    agent = create_agent()

    if mode == "code":
        code_hint = (
            "\n当前处于 code 模式。请优先使用 read_file、code、shell、write_file、run_tests "
            "等工具完成代码任务，必要时再调用 screenshot 等桌面工具。"
        )
        agent.instructions = (agent.instructions or "") + code_hint

    result = run_task(agent, task)
    print(result)


if __name__ == "__main__":
    main()
