"""Example: drive the calculator app to compute a sum.

Requires a configured LLM API key in `.env` (see `.env.example`).
Run from the project root:

    python examples/calculator_example.py
"""

from agent_controller.cli import create_agent


def main() -> None:
    agent = create_agent()
    task = "打开计算器，计算 23 + 47，然后把结果告诉我。"
    result = agent.run(task)
    print("=== Result ===")
    print(result)


if __name__ == "__main__":
    main()
