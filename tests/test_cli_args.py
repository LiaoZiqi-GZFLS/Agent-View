"""Pure arg-routing helper for chat-default behavior."""
from agent_controller.cli import _resolve_raw_args

KNOWN = {"run", "init", "compact", "context", "chat"}


def test_empty_args_default_to_chat():
    assert _resolve_raw_args([], KNOWN) == ["chat"]


def test_bare_task_string_gets_implicit_run():
    assert _resolve_raw_args(["打开计算器"], KNOWN) == ["run", "打开计算器"]


def test_known_subcommand_unchanged():
    assert _resolve_raw_args(["chat"], KNOWN) == ["chat"]
    assert _resolve_raw_args(["init"], KNOWN) == ["init"]
    assert _resolve_raw_args(["run", "x"], KNOWN) == ["run", "x"]


def test_flag_first_unchanged():
    assert _resolve_raw_args(["--help"], KNOWN) == ["--help"]


def test_build_parser_chat_fresh_flag():
    from agent_controller.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["chat", "--fresh"])
    assert args.command == "chat"
    assert args.fresh is True


def test_build_parser_chat_without_fresh_defaults_false():
    from agent_controller.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["chat"])
    assert args.command == "chat"
    assert args.fresh is False
