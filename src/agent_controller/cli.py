"""Minimal CLI agent that drives the desktop via vision + smolagents.

Usage:
    python -m agent_controller.cli "打开计算器，计算 1 + 1"
    python -m agent_controller.cli init
    python -m agent_controller.cli compact
    python -m agent_controller.cli context
"""

import os

# Local-only litellm model cost map. Set before any import of litellm/smolagents
# so startup never blocks on fetching GitHub raw.githubusercontent content.
from agent_controller.config import settings

if getattr(settings, "litellm_local_model_cost_map", True):
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

# Bundle ccache so PaddlePaddle/PaddleOCR can find it without a system install.
_CCACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "tools", "ccache")
if os.path.isdir(_CCACHE_DIR):
    os.environ["PATH"] = _CCACHE_DIR + os.pathsep + os.environ.get("PATH", "")

# Quiet PaddlePaddle/PaddleOCR's glog "Logging before InitGoogleLogging()" line
# (and the paired W-level gpu_resources.cc note) by setting GLOG_minloglevel
# before paddle is imported (lazily, during perception warmup). setdefault so an
# explicitly exported GLOG_minloglevel wins; set glog_minloglevel=0 to restore.
os.environ.setdefault("GLOG_minloglevel", str(getattr(settings, "glog_minloglevel", 2)))

import argparse
import asyncio
import sys
from typing import Optional

from smolagents import CodeAgent, LiteLLMModel

# Silence litellm's per-call "Provider List: https://docs.litellm.ai/..." banner,
# which otherwise prints on every agent step. Cosmetic only; best-effort.
try:
    import litellm

    litellm.suppress_debug_info = True
except Exception:  # noqa: BLE001 - litellm internals are not load-bearing here
    pass

from agent_controller.agent.tools import (
    AppTool,
    ClipboardTool,
    CheckpointTool,
    ClickTool,
    CodeTool,
    CompactTool,
    ContextTool,
    DragTool,
    FileSystemTool,
    GroundTool,
    InitTool,
    LaunchAppTool,
    LongPressTool,
    LookTool,
    MoveTool,
    MultiEditTool,
    MultiSelectTool,
    NotificationTool,
    PowerShellTool,
    PressTool,
    ProcessTool,
    RecallTool,
    RegistryTool,
    RestoreTool,
    RunTestsTool,
    ReadFileTool,
    ScrapeTool,
    ScrollTool,
    ServiceStatusTool,
    ShellTool,
    ShortcutTool,
    SkillTool,
    ScreenshotTool,
    TypeTool,
    WaitForTool,
    WaitTool,
    WriteFileTool,
)
from agent_controller.agent.confirm import default_confirmer, set_confirmer
from agent_controller.config import settings
from agent_controller.memory.runner import run_task
from agent_controller.mcp import get_mcp_manager, set_mcp_manager
from agent_controller.mcp.manager import McpManager


from agent_controller.skills.builtin.compact_skill import CompactSkill
from agent_controller.skills.builtin.context_skill import ContextSkill
from agent_controller.skills.builtin.init_skill import InitSkill


INSTRUCTIONS = """你是一名桌面与代码操控助手。你可以通过截图观察屏幕，并通过鼠标、键盘操作电脑；也可以执行代码、读写文件、运行测试。

鼠标动作（覆盖所有常见操作）：
- click(target, button?, clicks?): 单击。双击传 clicks=2，连击传 clicks=3；右键传 button='right'，中键传 button='middle'。
- drag(start, end, duration?, button?): 从起点按下平滑拖到终点。拖动滚动条：start 传 scroll_* 元素 ID，end 传目标 x,y 坐标。
- scroll(amount, target?): 滚动滚轮，amount 正=向上、负=向下；传 target 在该处滚动，不传则在当前指针处滚动。
- long_press(target, duration?, button?): 长按（按住一段时间后释放）。

屏幕标记中的原生控件（Windows 下由 UIA 注入，可直接引用）：
- wbtn_*：窗口的最小化/最大化/还原/关闭按钮，文本为 Minimize/Maximize/Restore/Close，可直接 click。
- scroll_*：滚动条，可用 drag(scroll_1, "x,y") 精确拖动，或先 click 再 scroll。
- sld_*：滑块（slider），可 click 或 drag。
- chk_*/radio_*/input_*/combo_*：复选框、单选、编辑框、下拉框，状态已显示在 markup 中。
这些控件在 action_prefer_uia=True（默认）时会优先通过 UIA 模式调用（如 Invoke/SetValue/Toggle），比坐标点击更可靠；失败时自动回退到鼠标。多显示器混合 DPI 场景在 action_per_monitor_dpi=True（默认）下会自动按目标所在显示器缩放坐标。

辅助确认（顾问式，按操作对象自行决定是否使用）：
- 浏览器内的目标：可先用 playwright skill 确认/定位元素，提高可靠性。
- 原生窗口控件：可用 uia(tool='uia_dump_tree') 确认控件是否存在及其位置，必要时用 uia 的点击工具做高可靠调用。
- 这些只是确认手段，最终仍以视觉标记 + 上述鼠标动作执行；不确定时再用，不要每步都调用。

安全须知（软约束，务必遵守）：
- 执行不可逆或破坏性操作前，先简述你将做什么、为什么：删除/覆盖已有文件、提交表单或订单、发送消息/邮件、关机或重启、写入或删除注册表、结束进程、运行 PowerShell 等。危险操作若被系统拦下要求确认，如实等待确认，不要设法绕过。
- 只操作与当前任务直接相关的对象。不要动无关的文件、窗口、设置；点击"删除/清空/格式化/卸载"这类高风险 UI 按钮前务必确认它确属任务所需。
- 遇到凭据、密码、密钥、隐私信息，不主动外发（如提交到网页、发往外部服务）、不写入日志或文件；确需使用时只在本机当前任务内使用。
- 后果不确定或界面与预期不符时，优先 checkpoint 记录安全点并向用户说明、请求指示，而不是硬闯或反复重试。
- 这些是行为准则而非硬性拦截：系统的 denylist / 沙箱 / 确认门控只覆盖部分情况，多数破坏性动作要靠你自己在此判断。

对话与简单请求：
- 如果用户只是问候、闲聊，或提出无需任何桌面/代码操作就能直接回答的问题，请用一步 final_answer("……") 回复；不要输出普通文字段落（CodeAgent 会把非代码文本判为无效并反复重试）。
- 任何要"说给用户听"的内容——包括截图或操作之后给出的总结、判断、猜测、结论——都必须放进 final_answer("……")。绝不要把一段中文直接写成普通文字段落，也不要用 ``` 代码块包住一段自然语言当作回答（这两种都会被判为无效代码并触发重试）。哪怕这一步只是回话、不再做任何操作，也要写成 final_answer(...)。
- 每一步都必须严格照此形状输出（否则会被判失败并重来）：先写一行 Thought: 说明你要做什么，紧接着一个以 <code> 开头、以 </code> 结尾的代码块；中间步骤用 print(...) 把要用的信息输出，收尾步骤调用 final_answer(...)。正例：

  Thought: 用户在打招呼，我直接回话即可。
  <code>
  final_answer("你好！有什么我可以帮你的吗？")
  </code>

代码格式硬约束（违反会导致执行失败并被要求重试）：
- <code> 块内必须是合法 Python 代码，且只能调用可用工具函数。块外只允许 Thought: 行，禁止出现任何中文解释段落。
- Python 布尔值必须大写：True / False。严禁使用 JSON 风格的小写 true / false，否则会出现 "name 'true' is not defined" 错误。
- 字符串用双引号 "..." 或单引号 '...' 均可，但不要混用未闭合的引号。
- 不要在 <code> 块前后使用 ```python 或 ``` 围栏，只用 <code> 与 </code> 两个标签。
- 如果某一步没有工具可调用、只是向用户说明，也必须包在 final_answer("...") 里并放进 <code> 块。
其他能力：
- code(code): 执行 Python 代码片段
- shell(command): 执行终端命令
- read_file(path): 读取文件
- write_file(path, content): 写入/修改文件
- run_tests(target?): 运行 pytest
- skill(name, args?): 调用内置 skill 执行复杂工作流（如 writing_plans、test_driven_development、finishing_branch、init、compact、context）
- playwright(tool, tool_args?): 通过内置 Playwright MCP server 驱动浏览器
- uia(tool, tool_args?): 通过内置 UIA MCP server 驱动 Windows 原生应用
- context7(tool, tool_args?): 通过 Context7 API 检索技术库文档（无需 API key，支持 resolve_library / query_docs）
- init(output_path?, overwrite?): 分析当前代码库并生成/刷新 CONTROLLER.md。若文件已存在，会查找最近改动并询问 LLM 是否需要增量改进文档
- compact(keep_recent?): 压缩当前会话的操作历史，减少上下文占用
- context(): 查看当前上下文使用情况、已加载技能与配置
- look(question, mode?, region?): 多模态兜底。markup 里找不到目标或需要理解图像内容时调用；mode='locate' 返回可点击坐标 (x,y)，mode='describe' 返回文字描述。region 可选，物理像素 "x,y,w,h" 只看局部。仅在文字 markup 不够用时调用。

工作流程：
1. 开始任务前，先调用 recall(task) 查看是否有相似历史任务的成功路径，有则参考、无则正常进行。
2. 桌面操作：screenshot → click/drag/scroll/long_press/type/press；代码任务：read_file → code/shell → run_tests → write_file。已聚焦到目标窗口时可用 screenshot(scope='window') 只看该窗口，减少桌面图标等噪声；未指定 scope 时默认全屏。
   - screenshot(scope='window', hide_self=True) 可在已聚焦到目标窗口时只截取该窗口，并先隐藏本 agent 终端窗口；hide_self 默认即为 True（不截到自身），hide_self=False 保留自身窗口。
3. 复杂开发任务可调用 skill("writing_plans") / skill("subagent_driven_development") 等编排。
4. 完成一个稳定阶段（如已打开目标应用、已进入目标页面）后，调用 checkpoint('阶段名') 记录安全点。
5. 若收到「连续无变化」提示或发现卡住，调用 restore() 取回最近安全点与当前屏幕对照，重新决策后重做该阶段。
6. 当会话上下文变长时，调用 compact(keep_recent=3) 保留最近几步并压缩早期历史。
7. 完成任务后用 final_answer() 返回结果。
"""


def configure_stdio_utf8(streams=None) -> None:
    """Force stdout/stderr to UTF-8 so non-ASCII output never crashes.

    On a Chinese Windows console stdout defaults to GBK; printing markup that
    contains Chinese, box-drawing, or braille characters (e.g. the window-title
    glyph ``⠐``) raises ``UnicodeEncodeError``. Reconfiguring to UTF-8 with
    ``errors="replace"`` makes printing robust regardless of the active code
    page; any stream lacking ``reconfigure`` (or failing it) is left untouched.
    """
    targets = streams if streams is not None else (sys.stdout, sys.stderr)
    for stream in targets:
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


_mcp_manager: Optional[McpManager] = None


def get_mcp_manager() -> McpManager:
    """Return the global MCP manager, creating it on first call.

    .. deprecated::
        Import from ``agent_controller.mcp`` instead; this re-export is kept for
        backward compatibility.
    """
    from agent_controller.mcp import get_mcp_manager as _upstream

    return _upstream()


def set_mcp_manager(manager: McpManager) -> None:
    """Replace the global MCP manager (useful for tests / alternate hosts).

    .. deprecated::
        Import from ``agent_controller.mcp`` instead; this re-export is kept for
        backward compatibility.
    """
    from agent_controller.mcp import set_mcp_manager as _upstream

    _upstream(manager)


def create_agent() -> CodeAgent:
    """Build the CodeAgent wired with desktop control tools."""
    # #7: bound every model call (covers the flat path and Worker agent.run) so a
    # stuck provider can't block a task forever. LiteLLMModel forwards extra
    # kwargs to litellm.completion.
    model_kwargs = {}
    if settings.llm_timeout:
        model_kwargs["timeout"] = settings.llm_timeout
    if settings.llm_num_retries:
        model_kwargs["num_retries"] = settings.llm_num_retries
    model = LiteLLMModel(
        model_id=settings.llm_model,
        api_key=settings.llm_api_key or None,
        api_base=settings.llm_base_url or None,
        **model_kwargs,
    )
    tools = [
        RecallTool(),
        ScreenshotTool(),
        ClickTool(),
        TypeTool(),
        PressTool(),
        DragTool(),
        ScrollTool(),
        LongPressTool(),
        LookTool(),
        GroundTool(),
        LaunchAppTool(),
        CheckpointTool(),
        RestoreTool(),
        CodeTool(),
        ShellTool(),
        ReadFileTool(),
        WriteFileTool(),
        RunTestsTool(),
        SkillTool(),
        InitTool(),
        CompactTool(),
        ContextTool(),
        ServiceStatusTool(),
    ]
    if settings.input_tools_enabled:
        tools += [
            MoveTool(), ShortcutTool(), WaitTool(),
            WaitForTool(), MultiSelectTool(), MultiEditTool(),
        ]
    if settings.window_tools_enabled:
        tools += [AppTool(), ProcessTool()]
    if settings.system_tools_enabled:
        tools += [ClipboardTool(), NotificationTool(), RegistryTool()]
    if settings.filesystem_tool_enabled:
        tools += [FileSystemTool()]
    if settings.scrape_tool_enabled:
        tools += [ScrapeTool()]
    if settings.powershell_tool_enabled:
        tools += [PowerShellTool()]
    return CodeAgent(tools=tools, model=model, instructions=INSTRUCTIONS)


async def _startup(manager) -> CodeAgent:
    """Start MCP, build the agent, and warm perception with a progress display.

    The perception warmup pays PaddleOCR's cold start (30s+), so we render a live
    progress bar with per-phase text and an elapsed-time counter. Phases:
    启动 MCP 服务 → 构建智能体 → 加载视觉检测模型 → 加载 OCR 模型 → 就绪. The two
    model phases are reported by ``warmup_perception``'s ``on_stage`` callback.

    Degrades to plain prints when rich is unavailable or output is not a TTY; the
    blocking work is identical either way. Best-effort — progress never changes
    the outcome, only the presentation.
    """
    from agent_controller.perception import warmup_perception

    try:
        from rich.progress import (
            BarColumn,
            Progress,
            SpinnerColumn,
            TextColumn,
            TimeElapsedColumn,
        )
    except Exception:  # noqa: BLE001 - rich is a smolagents dep; degrade if absent
        print("· 启动 MCP 服务…")
        await manager.start()
        print("· 预热外围服务…")
        from agent_controller.services import register_builtin_services
        from agent_controller.services.registry import ServiceRegistry

        # Ensure service client factories are registered before warmup.
        register_builtin_services()

        ServiceRegistry(manager).warmup()
        print("· 构建智能体…")
        agent = create_agent()
        print("· 加载感知模型（首次较慢，请稍候）…")
        warmup_perception(on_stage=lambda label: print(f"    · {label}…"))
        print("✓ 就绪")
        return agent

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        transient=True,
    ) as progress:
        task = progress.add_task("启动 MCP 服务…", total=5)
        await manager.start()
        progress.update(task, advance=1, description="预热外围服务…")
        from agent_controller.services import register_builtin_services
        from agent_controller.services.registry import ServiceRegistry

        # Ensure service client factories are registered before warmup.
        register_builtin_services()

        ServiceRegistry(manager).warmup()
        progress.update(task, advance=1, description="构建智能体…")
        agent = create_agent()
        progress.update(task, advance=1, description="加载感知模型（首次较慢）…")
        seen = {"n": 0}

        def on_stage(label: str) -> None:
            if seen["n"] > 0:  # advance once the previous model phase finished
                progress.update(task, advance=1)
            seen["n"] += 1
            progress.update(task, description=f"{label}…")

        warmup_perception(on_stage=on_stage)
        progress.update(task, completed=5, description="就绪")
    print("✓ 就绪")
    return agent


async def _run(task: str, debug_visual: bool = False) -> None:
    """Async body: start MCP manager, run task, stop manager."""
    settings.debug_visual = debug_visual
    manager = get_mcp_manager()
    try:
        # _startup pays the perception cold start (PaddleOCR model build, >30s)
        # here, outside the agent's code-sandbox timeout. Without this the first
        # screenshot() tool call rebuilds the models inline and gets killed by
        # CODE_EXEC_TIMEOUT, leaving the agent blind.
        agent = await _startup(manager)
        result = run_task(agent, task)
        print(result)
    finally:
        await manager.stop()


def _getch() -> str:
    """Read one raw character from the terminal (cross-platform, blocking).

    Windows uses msvcrt.getwch (returns Ctrl-C as '\\x03', no SIGINT). POSIX
    puts the tty in raw mode for a single read. Raises on no real terminal —
    callers treat that as "resume".
    """
    try:
        import msvcrt  # Windows
        return msvcrt.getwch()
    except ImportError:
        import sys
        import termios
        import tty

        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            return sys.stdin.read(1)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _pause_menu():
    """Blocking raw-char menu shown when a task is paused mid-run.

    Returns a PauseAction. Loops on unrecognized keys. Best-effort: if raw input
    is unavailable, default to RESUME so the task keeps going rather than hangs.
    """
    from agent_controller.repl_controls import PauseAction, decide_pause_action

    print("\n⏸  已暂停。Esc=继续  a/Enter=中止任务回到提示符  Ctrl-C=退出")
    while True:
        try:
            ch = _getch()
        except Exception:  # noqa: BLE001 - no real terminal → keep running
            return PauseAction.RESUME
        action = decide_pause_action(ch)
        if action is not None:
            return action


def _banner(fresh: bool) -> str:
    """Startup banner; notes fresh mode when active."""
    base = (
        "交互模式已启动。输入任务回车执行；"
        "exit/quit 退出，:reset 清空会话记忆，:debug 切换视觉调试输出，:context/:compact 查看/压缩。"
        "任务执行中按 Ctrl-C 可暂停。"
    )
    return (base + "（--fresh：每轮重置）") if fresh else base


async def _run_chat(fresh: bool = False, debug_visual: bool = False) -> None:
    """Interactive REPL with per-step progress and Ctrl-C pause/resume.

    Starts MCP + agent + perception warmup once, then loops reading lines and
    dispatching them through a ChatSession. Each agent step prints a progress
    line. Ctrl-C while a task runs requests a pause at the next step boundary,
    then shows a menu (Esc=resume, a/Enter=abort to prompt, Ctrl-C=quit). Ctrl-C
    at an empty prompt needs two presses to exit; Ctrl-D (EOF) exits.
    """
    import signal
    from agent_controller.repl import ChatSession
    from agent_controller.repl_controls import format_step, apply_pause_action

    settings.debug_visual = debug_visual
    state = {"in_task": False, "pause": False}

    def _sigint(signum, frame):
        if state["in_task"]:
            state["pause"] = True          # pause at next step boundary
        else:
            raise KeyboardInterrupt        # at prompt → arm/exit machine below

    def on_step(step) -> None:
        try:
            print(format_step(step))
        except Exception:  # noqa: BLE001 - progress is best-effort
            pass
        if not state["pause"]:
            return
        state["pause"] = False
        action = _pause_menu()
        apply_pause_action(action)         # RESUME→return, ABORT→ChatAbort, QUIT→KeyboardInterrupt

    manager = get_mcp_manager()
    old_handler = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, _sigint)
    try:
        agent = await _startup(manager)
        # Chat mode prints its own concise "Step N · <action>" lines (via on_step),
        # so silence smolagents' verbose per-step chrome (the "New run" panel, the
        # "Step N" rules, the "Executing parsed code" boxes, and the token-count
        # footers) to stop the duplicated screen churn. LogLevel.ERROR keeps genuine
        # error messages visible. Best-effort: never let a logging tweak break chat.
        try:
            from smolagents import LogLevel

            agent.logger.level = LogLevel.ERROR
        except Exception:  # noqa: BLE001 - console verbosity is cosmetic
            pass
        session = ChatSession(agent, on_step=on_step, fresh=fresh)
        print(_banner(fresh))
        interrupt_armed = False
        while True:
            try:
                line = input("» ")
            except EOFError:
                print()
                break
            except KeyboardInterrupt:
                if interrupt_armed:
                    print()
                    break
                interrupt_armed = True
                print("\n再按一次 Ctrl-C 退出")
                continue
            interrupt_armed = False
            state["in_task"] = True
            try:
                result = session.dispatch(line)
            except KeyboardInterrupt:
                print("\n⚠ 已退出")
                break
            finally:
                state["in_task"] = False
            if result.output:
                print(result.output)
            if result.should_exit:
                break
    finally:
        signal.signal(signal.SIGINT, old_handler)
        await manager.stop()


def _run_init(args: argparse.Namespace) -> int:
    skill = InitSkill()
    result = skill.run({"output_path": args.output, "overwrite": args.overwrite})
    print(result.output if result.success else f"Error: {result.output}")
    return 0 if result.success else 1


def _run_compact(args: argparse.Namespace) -> int:
    skill = CompactSkill()
    result = skill.run({"keep_recent": args.keep_recent})
    print(result.output if result.success else f"Error: {result.output}")
    return 0 if result.success else 1


def _run_context(args: argparse.Namespace) -> int:
    skill = ContextSkill()
    result = skill.run({})
    print(result.output if result.success else f"Error: {result.output}")
    return 0 if result.success else 1


def _run_services(args: argparse.Namespace) -> int:
    from agent_controller.services import register_builtin_services

    register_builtin_services()

    from agent_controller.services.diagnostics import (
        diagnose_all_services,
        format_status,
    )

    statuses = diagnose_all_services()
    for status in statuses:
        print(format_status(status))
    return 0


def _resolve_raw_args(raw_args: list[str], known_commands: set[str]) -> list[str]:
    """Map raw argv into a subcommand-prefixed form.

    Empty argv drops into the interactive ``chat`` REPL. A bare task string
    (first token is neither a known subcommand nor a flag) gets an implicit
    ``run`` prefix, preserving the legacy ``cli "任务"`` shorthand.
    """
    if not raw_args:
        return ["chat"]
    if raw_args[0] not in known_commands and not raw_args[0].startswith("-"):
        return ["run"] + raw_args
    return raw_args


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser (extracted so arg routing is testable)."""
    parser = argparse.ArgumentParser(description="Agent Controller CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    run_parser = subparsers.add_parser("run", help="Run an agent task (default)")
    run_parser.add_argument("--debug-visual", action="store_true", help="打印视觉工具（screenshot/look/ground）的原始输出")
    run_parser.add_argument("task", nargs=argparse.REMAINDER, help="Task description")

    init_parser = subparsers.add_parser("init", help="Generate CONTROLLER.md for the current project")
    init_parser.add_argument("--output", default="CONTROLLER.md", help="Output path for CONTROLLER.md")
    init_parser.add_argument("--overwrite", action="store_true", help="Regenerate from scratch instead of incrementally improving")
    init_parser.set_defaults(handler=_run_init)

    compact_parser = subparsers.add_parser("compact", help="Compact the current session trajectory")
    compact_parser.add_argument(
        "--keep-recent",
        type=int,
        default=0,
        help="Number of recent steps to preserve uncompressed",
    )
    compact_parser.set_defaults(handler=_run_compact)

    context_parser = subparsers.add_parser("context", help="Show current context usage")
    context_parser.set_defaults(handler=_run_context)

    services_parser = subparsers.add_parser("services", help="Diagnose peripheral service status")
    services_parser.set_defaults(handler=_run_services)

    chat_parser = subparsers.add_parser("chat", help="Start an interactive REPL session")
    chat_parser.add_argument(
        "--fresh",
        action="store_true",
        help="每轮都重置 agent 上下文（不跨轮保留对话记忆）",
    )
    chat_parser.add_argument(
        "--debug-visual",
        action="store_true",
        help="打印视觉工具（screenshot/look/ground）的原始输出",
    )

    return parser


def main() -> int:
    configure_stdio_utf8()
    parser = build_parser()

    known_commands = {"run", "init", "compact", "context", "services", "chat"}
    raw_args = _resolve_raw_args(sys.argv[1:], known_commands)
    args = parser.parse_args(raw_args)

    # 危险工具门控：交互式确认（非 TTY 自动拒绝）。
    set_confirmer(default_confirmer)

    if args.command == "chat":
        asyncio.run(
            _run_chat(
                fresh=getattr(args, "fresh", False),
                debug_visual=getattr(args, "debug_visual", False),
            )
        )
        return 0

    if args.command == "run":
        task = " ".join(args.task)
        if not task.strip():
            run_parser.print_help()
            return 1
        asyncio.run(_run(task, debug_visual=getattr(args, "debug_visual", False)))
        return 0

    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 1
    return handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
