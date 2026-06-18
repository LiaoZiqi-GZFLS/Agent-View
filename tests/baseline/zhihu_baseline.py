"""
知乎网页端基线自动化测试脚本
================================
实习项目「Agent Controller」—— 知乎阶段 MVP 基线测试

技术栈：Kimi WebBridge（控制用户真实浏览器，利用用户登录态）
目标：验证知乎最简自动化流程（登录 → 写草稿 → 截图）是否可行，并记录基线耗时。

作者：基线测试开发者（Agent）
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Dict, Optional

# ──────────────────────────────────────────────────────────
# 配置区
# ──────────────────────────────────────────────────────────
WEBBRIDGE_URL = os.environ.get("WEBBRIDGE_URL", "http://127.0.0.1:10086")
SESSION_NAME = os.environ.get("SESSION_NAME", "agent-zhihu-baseline")
GROUP_TITLE = os.environ.get("GROUP_TITLE", "知乎基线测试")

# 项目根目录（脚本位于 tests/baseline/，向上两级到项目根目录）
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
# 截图保存目录
SCREENSHOT_DIR = PROJECT_ROOT / "data" / "screenshots"
SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)

# 测试内容（标题 / 正文）—— 使用简单中文，确保编码安全
TEST_TITLE = "【基线测试】Agent Controller 自动化文章"
TEST_BODY = (
    "这是一篇由 Agent Controller 自动撰写的基线测试文章。\n\n"
    "本测试用于验证：\n"
    "1. Kimi WebBridge 与知乎网页的连通性\n"
    "2. 编辑器 fill 操作对 contenteditable 的支持程度\n"
    "3. 整体流程的耗时与稳定性\n\n"
    "如果本文被成功创建，则基线测试通过 ✅"
)

# ──────────────────────────────────────────────────────────
# 日志工具
# ──────────────────────────────────────────────────────────

# 兼容无 loguru 的环境
loguru_imported = False
logger: Any = None  # type: ignore

try:
    from loguru import logger
    loguru_imported = True
except Exception:
    pass

if not loguru_imported:
    import logging

    class _ColoredFormatter(logging.Formatter):
        """简单带颜色控制台格式化器"""
        COLORS = {
            "DEBUG": "\x1b[36m",      # cyan
            "INFO": "\x1b[32m",       # green
            "WARNING": "\x1b[33m",    # yellow
            "ERROR": "\x1b[31m",      # red
            "CRITICAL": "\x1b[35m",   # magenta
        }
        RESET = "\x1b[0m"

        def format(self, record: logging.LogRecord) -> str:
            color = self.COLORS.get(record.levelname, "")
            prefix = f"[{datetime.now().strftime('%H:%M:%S')}] [{record.levelname}] "
            return f"{color}{prefix}{record.getMessage()}{self.RESET}"

    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(_ColoredFormatter())
    _root = logging.getLogger("zhihu_baseline")
    _root.addHandler(_handler)
    _root.setLevel(logging.DEBUG)
    logger = _root


def _log_info(msg: str) -> None:
    logger.info(msg)


def _log_debug(msg: str) -> None:
    logger.debug(msg)


def _log_warn(msg: str) -> None:
    logger.warning(msg)


def _log_error(msg: str) -> None:
    logger.error(msg)


# ──────────────────────────────────────────────────────────
# 数据模型：时间戳记录
# ──────────────────────────────────────────────────────────

@dataclass
class StepRecord:
    """单个步骤的执行记录"""
    name: str
    start_time: float
    end_time: float = 0.0
    success: bool = False
    error: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        if self.end_time == 0.0:
            return 0.0
        return self.end_time - self.start_time


@dataclass
class BaselineResult:
    """整个基线测试的结果聚合"""
    steps: list[StepRecord] = field(default_factory=list)
    overall_start: float = 0.0
    overall_end: float = 0.0

    @property
    def total_duration(self) -> float:
        if self.overall_end == 0.0 or self.overall_start == 0.0:
            return 0.0
        return self.overall_end - self.overall_start

    def add_step(self, record: StepRecord) -> None:
        self.steps.append(record)

    def print_summary(self) -> None:
        """打印耗时统计表"""
        print("\n" + "=" * 60)
        print("知乎基线测试 — 执行耗时统计")
        print("=" * 60)
        print(f"{'步骤':<20} {'耗时(秒)':>10} {'状态':>8}")
        print("-" * 60)
        for s in self.steps:
            status = "✅ 成功" if s.success else "❌ 失败"
            print(f"{s.name:<20} {s.duration:>10.3f} {status:>8}")
        print("-" * 60)
        print(f"{'总计':<20} {self.total_duration:>10.3f}")
        print("=" * 60)


# ──────────────────────────────────────────────────────────
# 重试装饰器
# ──────────────────────────────────────────────────────────

def with_retry(max_retries: int = 3, backoff: float = 1.0):
    """
    异步重试装饰器。

    参数:
        max_retries: 最大重试次数（含首次尝试）
        backoff: 每次重试后等待的秒数（指数退避）
    """
    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            last_error: Optional[Exception] = None
            for attempt in range(1, max_retries + 1):
                try:
                    return await func(*args, **kwargs)
                except Exception as e:
                    last_error = e
                    _log_warn(f"[重试] {func.__name__} 第 {attempt} 次失败: {e}")
                    if attempt < max_retries:
                        wait = backoff * (2 ** (attempt - 1))
                        _log_warn(f"  -> 等待 {wait:.1f} 秒后重试...")
                        await asyncio.sleep(wait)
            raise last_error if last_error else RuntimeError("未知错误")
        return wrapper
    return decorator


# ──────────────────────────────────────────────────────────
# WebBridge 封装
# ──────────────────────────────────────────────────────────

class WebBridgeClient:
    """
    Kimi WebBridge 的异步封装客户端。
    Windows 环境下，所有含非 ASCII 字符的请求均通过临时 JSON 文件发送。
    """

    def __init__(self, url: str = WEBBRIDGE_URL, session: str = SESSION_NAME):
        self.url = url.rstrip("/")
        self.session = session
        self._closed = False

    # ── 底层请求 ──

    def _webbridge_command(self, action: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """
        同步发送 WebBridge 命令。
        Windows 上必须将 JSON 写入临时文件，用 curl.exe --data-binary 发送。
        """
        payload = {"action": action, "args": args, "session": self.session}
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8")
        json.dump(payload, tmp, ensure_ascii=False)
        tmp.close()

        try:
            cmd = (
                f'curl.exe -s -X POST {self.url}/command '
                f'-H "Content-Type: application/json" '
                f'--data-binary "@{tmp.name}"'
            )
            _log_debug(f"[WebBridge] action={action} args={json.dumps(args, ensure_ascii=False)[:200]}")
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True, encoding="utf-8")
            if result.returncode != 0:
                raise RuntimeError(f"curl 失败: {result.stderr or result.stdout}")
            try:
                return json.loads(result.stdout)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"返回非 JSON: {result.stdout[:200]}") from exc
        finally:
            try:
                os.unlink(tmp.name)
            except Exception:
                pass

    async def _async_command(self, action: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """异步包装：在后台线程执行同步命令，避免阻塞事件循环"""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._webbridge_command, action, args)

    # ── 高阶 API ──

    @with_retry(max_retries=3, backoff=1.0)
    async def navigate(self, url: str, new_tab: bool = True, group_title: Optional[str] = None) -> Dict[str, Any]:
        """导航到指定 URL"""
        args: Dict[str, Any] = {"url": url, "newTab": new_tab}
        if group_title:
            args["group_title"] = group_title
        return await self._async_command("navigate", args)

    @with_retry(max_retries=3, backoff=1.0)
    async def snapshot(self) -> Dict[str, Any]:
        """获取页面 accessibility tree（含 @e 语义引用）"""
        return await self._async_command("snapshot", {})

    @with_retry(max_retries=3, backoff=1.0)
    async def click(self, selector: str) -> Dict[str, Any]:
        """点击元素（支持 @e 引用或 CSS 选择器）"""
        return await self._async_command("click", {"selector": selector})

    @with_retry(max_retries=3, backoff=1.0)
    async def fill(self, selector: str, value: str) -> Dict[str, Any]:
        """
        填充输入框或 contenteditable 编辑器。
        Windows 下中文通过文件体发送，天然避免编码问题。
        """
        return await self._async_command("fill", {"selector": selector, "value": value})

    @with_retry(max_retries=3, backoff=1.0)
    async def screenshot(self, path: Optional[str] = None, format_: str = "png", quality: Optional[int] = None) -> Dict[str, Any]:
        """截图；返回 {format, path, sizeBytes, mimeType}"""
        args: Dict[str, Any] = {"format": format_}
        if path:
            args["path"] = path
        if quality is not None:
            args["quality"] = quality
        return await self._async_command("screenshot", args)

    @with_retry(max_retries=3, backoff=1.0)
    async def evaluate(self, code: str) -> Dict[str, Any]:
        """在页面执行 JavaScript"""
        return await self._async_command("evaluate", {"code": code})

    @with_retry(max_retries=3, backoff=1.0)
    async def find_tab(self, url: str, active: bool = False) -> Dict[str, Any]:
        """查找已打开的 tab 并设为当前 tab"""
        return await self._async_command("find_tab", {"url": url, "active": active})

    @with_retry(max_retries=3, backoff=1.0)
    async def list_tabs(self) -> Dict[str, Any]:
        """列出当前 session 所有 tab"""
        return await self._async_command("list_tabs", {})

    @with_retry(max_retries=3, backoff=1.0)
    async def close_tab(self) -> Dict[str, Any]:
        """关闭当前 tab"""
        return await self._async_command("close_tab", {})

    @with_retry(max_retries=3, backoff=1.0)
    async def close_session(self) -> Dict[str, Any]:
        """关闭整个 session 的所有 tab"""
        return await self._async_command("close_session", {})

    # ── 辅助检查 ──

    async def ensure_running(self) -> bool:
        """
        检查 WebBridge 是否可用；若不可用则尝试启动。
        返回 True 表示可用，False 表示无法启动。
        """
        # 先尝试简单 ping
        try:
            _log_info("[检查] 探测 WebBridge 状态...")
            pong = await self._async_command("list_tabs", {})
            if "success" in pong or "tabs" in pong:
                _log_info("[检查] WebBridge 已在线 ✅")
                return True
        except Exception as e:
            _log_warn(f"[检查] WebBridge 未响应: {e}")

        # 尝试启动
        _log_info("[启动] 尝试启动 WebBridge...")
        try:
            self._start_webbridge_daemon()
            # 等待 3 秒后再次探测
            await asyncio.sleep(3.0)
            pong = await self._async_command("list_tabs", {})
            if "success" in pong or "tabs" in pong:
                _log_info("[启动] WebBridge 启动成功 ✅")
                return True
        except Exception as e:
            _log_error(f"[启动] 启动失败: {e}")
        return False

    def _start_webbridge_daemon(self) -> None:
        """启动 WebBridge 守护进程（Windows）"""
        webbridge_exe = os.path.expandvars(r"%USERPROFILE%\.kimi-webbridge\bin\kimi-webbridge.exe")
        if not os.path.exists(webbridge_exe):
            # fallback 到常见路径
            fallbacks = [
                os.path.expandvars(r"%USERPROFILE%\.kimi-webbridge\bin\kimi-webbridge.exe"),
                os.path.expandvars(r"%LOCALAPPDATA%\kimi-webbridge\bin\kimi-webbridge.exe"),
                r"C:\Users\%USERNAME%\.kimi-webbridge\bin\kimi-webbridge.exe",
            ]
            for p in fallbacks:
                p = os.path.expandvars(p)
                if os.path.exists(p):
                    webbridge_exe = p
                    break
            else:
                raise FileNotFoundError(
                    "找不到 kimi-webbridge.exe。请确保 WebBridge 已安装：\n"
                    "https://www.kimi.com/zh-cn/features/webbridge"
                )
        _log_info(f"[启动] 执行: {webbridge_exe} start")
        # 使用 Popen 不阻塞，让它在后台运行
        subprocess.Popen(
            [webbridge_exe, "start"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )

    async def __aenter__(self) -> "WebBridgeClient":
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        if not self._closed:
            try:
                await self.close_session()
            except Exception:
                pass
            self._closed = True


# ──────────────────────────────────────────────────────────
# 知乎基线测试逻辑
# ──────────────────────────────────────────────────────────

class ZhihuBaseline:
    """
    知乎基线测试流程：
    1. 启动 WebBridge → 2. 导航首页 → 3. 检查登录 → 4. 导航编辑器 → 5. 填写标题正文 → 6. 截图 → 7. 统计
    """

    def __init__(self, client: WebBridgeClient):
        self.client = client
        self.result = BaselineResult()

    async def _step(self, name: str, coro, **extra) -> Any:
        """
        包装一个异步步骤，自动记录时间戳、捕获异常、写入 result。
        """
        record = StepRecord(name=name, start_time=time.time())
        _log_info(f"[步骤] >>> {name} ...")
        try:
            result = await coro
            record.success = True
            record.end_time = time.time()
            record.extra = extra
            _log_info(f"[步骤] <<< {name} 完成，耗时 {record.duration:.3f}s")
            self.result.add_step(record)
            return result
        except Exception as e:
            record.success = False
            record.end_time = time.time()
            record.error = str(e)
            record.extra = extra
            _log_error(f"[步骤] <<< {name} 失败，耗时 {record.duration:.3f}s — {e}")
            self.result.add_step(record)
            raise

    # ── 各步骤实现 ──

    async def step_1_ensure_webbridge(self) -> bool:
        """步骤 1：确保 WebBridge 在线"""
        return await self._step(
            "启动 WebBridge",
            self.client.ensure_running()
        )

    async def step_2_navigate_home(self) -> Dict[str, Any]:
        """步骤 2：导航到知乎首页"""
        return await self._step(
            "导航知乎首页",
            self.client.navigate("https://www.zhihu.com", new_tab=True, group_title=GROUP_TITLE)
        )

    async def step_3_check_login(self) -> bool:
        """
        步骤 3：检查登录状态。
        策略：获取页面 accessibility tree，检查是否出现用户头像或用户名相关元素。
        如果未登录，则提示用户手动登录后重试。
        """
        async def _check():
            snap = await self.client.snapshot()
            tree_text = json.dumps(snap, ensure_ascii=False)
            # 知乎已登录标志：页面会出现用户头像或包含「提问」「写文章」等创作按钮
            login_indicators = ["写文章", "提问", "创作中心", "个人中心", "消息", "私信"]
            for indicator in login_indicators:
                if indicator in tree_text:
                    _log_info(f"[登录检测] 发现已登录标志: 「{indicator}」")
                    return True

            # 未登录标志：出现「登录」或「注册」按钮
            if "登录" in tree_text or "注册" in tree_text or "登录知乎" in tree_text:
                _log_warn("[登录检测] 未检测到登录态，页面存在登录/注册入口")
                return False
            # 兜底：如果既没有已登录标志也没有未登录标志，保守判断为未登录
            _log_warn("[登录检测] 无法明确判断是否登录，请人工确认")
            return False

        is_logged_in = await self._step("检查登录状态", _check())
        if not is_logged_in:
            _log_warn("=" * 60)
            _log_warn("请用户在浏览器中手动登录知乎后，按 Enter 继续...")
            _log_warn("=" * 60)
            # 在交互式环境中等待用户输入；非交互式时直接抛出
            if sys.stdin.isatty():
                input("[等待] 登录完成后请按 Enter 继续...")
                # 再次检查
                is_logged_in = await self._step("再次检查登录状态", _check())
            if not is_logged_in:
                raise RuntimeError("知乎未登录，无法继续基线测试。请手动登录后重试。")
        return True

    async def step_4_navigate_editor(self) -> Dict[str, Any]:
        """步骤 4：导航到知乎文章编辑器"""
        return await self._step(
            "导航写文章页面",
            self.client.navigate("https://zhuanlan.zhihu.com/write", new_tab=True)
        )

    async def step_5_fill_editor(self) -> Dict[str, Any]:
        """
        步骤 5：在编辑器中填写标题和正文。
        知乎编辑器采用 contenteditable（ProseMirror），使用 fill 操作。
        """
        async def _fill():
            # 先等待页面加载（通过 snapshot 轮询直到页面出现标题输入框或正文编辑器）
            max_wait = 30.0
            poll_interval = 1.0
            start_wait = time.time()
            title_selector = None
            body_selector = None

            while time.time() - start_wait < max_wait:
                snap = await self.client.snapshot()
                tree_text = json.dumps(snap, ensure_ascii=False)
                # 寻找标题输入框（通常是一个 input 或 textarea 或带有 placeholder 的 contenteditable）
                # 以及正文编辑器
                if "请输入标题" in tree_text or "标题" in tree_text:
                    # 尝试从 tree 中提取 @e 引用；这里降级为 CSS 选择器
                    title_selector = 'input[placeholder*="标题"]'
                if "请输入正文" in tree_text or "开始创作" in tree_text or "contenteditable" in tree_text:
                    body_selector = "[contenteditable=true]"

                if title_selector and body_selector:
                    break
                await asyncio.sleep(poll_interval)

            if not title_selector:
                # fallback：知乎标题通常是 .Input 或 .WriteTitle-input 或第一个 input
                title_selector = 'input.WriteTitle-input, input[placeholder*="标题"], .WriteIndex-titleInput'
            if not body_selector:
                body_selector = "[contenteditable=true]"

            _log_info(f"[编辑器] 使用标题选择器: {title_selector}")
            _log_info(f"[编辑器] 使用正文选择器: {body_selector}")

            # 填写标题
            _log_info(f"[编辑器] 填写标题: {TEST_TITLE}")
            title_res = await self.client.fill(title_selector, TEST_TITLE)
            _log_debug(f"[编辑器] 标题 fill 结果: {title_res}")
            await asyncio.sleep(0.5)

            # 填写正文
            _log_info(f"[编辑器] 填写正文（长度 {len(TEST_BODY)}）")
            body_res = await self.client.fill(body_selector, TEST_BODY)
            _log_debug(f"[编辑器] 正文 fill 结果: {body_res}")
            await asyncio.sleep(0.5)

            return {"title_result": title_res, "body_result": body_res}

        return await self._step("填写文章标题与正文", _fill())

    async def step_6_screenshot(self) -> str:
        """步骤 6：截图保存当前页面状态"""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = str(SCREENSHOT_DIR / f"zhihu_baseline_{ts}.png")

        async def _shot():
            res = await self.client.screenshot(path=path, format_="png")
            _log_info(f"[截图] 已保存: {res.get('path', path)} ({res.get('sizeBytes', '未知')} bytes)")
            return res.get("path", path)

        return await self._step("截图保存", _shot(), screenshot_path=path)

    async def run(self) -> BaselineResult:
        """执行完整基线测试流程"""
        self.result.overall_start = time.time()
        _log_info("=" * 60)
        _log_info("知乎基线测试开始")
        _log_info("=" * 60)

        try:
            await self.step_1_ensure_webbridge()
            await self.step_2_navigate_home()
            await self.step_3_check_login()
            await self.step_4_navigate_editor()
            await self.step_5_fill_editor()
            await self.step_6_screenshot()
        except Exception as e:
            _log_error(f"基线测试因异常终止: {e}")
        finally:
            self.result.overall_end = time.time()
            _log_info("=" * 60)
            _log_info("知乎基线测试结束")
            _log_info("=" * 60)
            self.result.print_summary()
        return self.result


# ──────────────────────────────────────────────────────────
# 主入口
# ──────────────────────────────────────────────────────────

async def main() -> None:
    """
    可运行的异步主入口。
    使用方式：
        python tests/baseline/zhihu_baseline.py
    """
    client = WebBridgeClient(url=WEBBRIDGE_URL, session=SESSION_NAME)
    baseline = ZhihuBaseline(client)
    try:
        result = await baseline.run()
        # 统计成功步骤数
        success_count = sum(1 for s in result.steps if s.success)
        total_count = len(result.steps)
        _log_info(f"基线测试完成: {success_count}/{total_count} 步骤成功")
        if success_count == total_count:
            _log_info("🎉 全部步骤通过，基线测试成功！")
        else:
            _log_warn("⚠️ 部分步骤失败，请检查日志定位问题。")
    finally:
        # 可选：关闭 session（如果不需要保留浏览器标签，取消注释）
        # await client.close_session()
        pass


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        _log_warn("用户中断")
    except Exception as exc:
        _log_error(f"未捕获异常: {exc}")
        raise
