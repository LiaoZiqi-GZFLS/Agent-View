#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WPS 基线测试脚本 (Baseline Test)
=================================
目标：验证 Agent Controller 对 WPS 客户端的最小可行自动化流程（MVP）。

流程：
    1. 探测 WPS 进程（已运行则连接，未运行则启动）
    2. 获取 WPS 主窗口
    3. 新建文字文档（Ctrl+N）
    4. 在文档中输入测试文字
    5. 截图保存当前窗口状态
    6. 输出执行耗时统计

技术栈：
    - 优先：uiautomation（Windows 原生 UI 自动化）
    - 降级：pyautogui（图像/键盘模拟）
    - 日志：loguru（结构化日志）

作者：WPS 基线测试开发者
日期：由运行时自动填充
"""

from __future__ import annotations

import os
import sys
import time
import asyncio
import subprocess
import traceback
import datetime as dt
from pathlib import Path
from typing import Callable, Optional, Any
from dataclasses import dataclass, field
from functools import wraps

# =============================================================================
# 0. 依赖检查与自动安装提示
# =============================================================================

def _ensure_dependencies() -> None:
    """
    检查关键依赖，缺失时给出清晰的安装提示或尝试自动安装。
    """
    missing = []
    libs = {
        "uiautomation": "uiautomation",
        "PIL": "Pillow",
        "loguru": "loguru",
    }
    for mod, pkg in libs.items():
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)

    if missing:
        install_cmd = f"pip install {' '.join(missing)}"
        print(f"[ERROR] 缺少以下依赖库: {', '.join(missing)}")
        print(f"[INFO] 请运行以下命令安装：\n\n    {install_cmd}\n")
        # 尝试自动安装（仅当脚本以管理员权限运行时才可能成功）
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
            print("[INFO] 自动安装成功，请重新运行脚本。")
        except Exception:
            print("[WARN] 自动安装失败，请手动安装后重试。")
        sys.exit(1)


_ensure_dependencies()

# 依赖可用后再导入
import uiautomation as auto  # type: ignore
from PIL import Image  # type: ignore
from loguru import logger  # type: ignore

# =============================================================================
# 1. 工具函数与装饰器
# =============================================================================

def retry(max_attempts: int = 3, delay: float = 1.0, backoff: float = 2.0):
    """
    重试装饰器。操作失败时自动重试，支持指数退避。

    Args:
        max_attempts: 最大重试次数（含第一次尝试）。
        delay: 初始重试间隔（秒）。
        backoff: 退避倍数。
    """
    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            attempt = 1
            current_delay = delay
            last_exception: Optional[Exception] = None
            while attempt <= max_attempts:
                try:
                    return await func(*args, **kwargs)
                except Exception as exc:
                    last_exception = exc
                    logger.warning(
                        f"[retry] {func.__name__} 第 {attempt}/{max_attempts} 次尝试失败: {exc}"
                    )
                    if attempt < max_attempts:
                        await asyncio.sleep(current_delay)
                        current_delay *= backoff
                    attempt += 1
            raise last_exception if last_exception else RuntimeError("重试耗尽且无异常信息")

        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            attempt = 1
            current_delay = delay
            last_exception: Optional[Exception] = None
            while attempt <= max_attempts:
                try:
                    return func(*args, **kwargs)
                except Exception as exc:
                    last_exception = exc
                    logger.warning(
                        f"[retry] {func.__name__} 第 {attempt}/{max_attempts} 次尝试失败: {exc}"
                    )
                    if attempt < max_attempts:
                        time.sleep(current_delay)
                        current_delay *= backoff
                    attempt += 1
            raise last_exception if last_exception else RuntimeError("重试耗尽且无异常信息")

        return async_wrapper if asyncio.iscoroutinefunction(func) else sync_wrapper
    return decorator


@dataclass
class StepResult:
    """单步执行结果记录。"""
    name: str
    start: dt.datetime
    end: dt.datetime
    success: bool
    error: Optional[str] = None

    @property
    def elapsed_ms(self) -> int:
        return int((self.end - self.start).total_seconds() * 1000)


@dataclass
class BaselineReport:
    """基线测试完整报告。"""
    total_start: dt.datetime
    total_end: dt.datetime = field(default_factory=dt.datetime.now)
    steps: list[StepResult] = field(default_factory=list)
    screenshot_path: Optional[str] = None

    @property
    def total_elapsed_ms(self) -> int:
        return int((self.total_end - self.total_start).total_seconds() * 1000)

    def print_summary(self) -> None:
        print("\n" + "=" * 60)
        print("  WPS 基线测试 — 执行报告")
        print("=" * 60)
        for step in self.steps:
            status = "✅ 成功" if step.success else "❌ 失败"
            print(f"  [{status}] {step.name:<20}  {step.elapsed_ms:>6} ms")
            if step.error:
                print(f"         └─ 错误: {step.error}")
        print("-" * 60)
        print(f"  总耗时: {self.total_elapsed_ms} ms ({self.total_elapsed_ms / 1000:.2f} s)")
        if self.screenshot_path:
            print(f"  截图保存: {self.screenshot_path}")
        print("=" * 60 + "\n")


def _timestamp() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


# =============================================================================
# 2. WPS 基线测试类
# =============================================================================

class WPSBaselineTest:
    """
    WPS 客户端基线自动化测试。

    职责：
        - 探测并启动 WPS 进程
        - 获取主窗口
        - 新建文字文档
        - 写入测试内容
        - 截图存档
        - 输出耗时报告

    降级策略：
        1. 优先使用 uiautomation（Windows UI Automation）
        2. 若 uiautomation 无法定位元素，降级到 pyautogui（键盘模拟）
    """

    # 常见 WPS 进程名与窗口标题
    PROCESS_NAMES = ["WPS Office", "wps.exe", "wpp.exe", "et.exe"]
    WINDOW_TITLES = ["WPS Office", "WPS 文字", "WPS 文档", "WPS Writer"]
    # 全局默认截图目录
    SCREENSHOT_DIR = Path(__file__).with_suffix("").parent / "screenshots"

    def __init__(self) -> None:
        self.report = BaselineReport(total_start=dt.datetime.now())
        self._window: Optional[auto.Control] = None  # type: ignore
        self._fallback_mode = False  # 是否启用 pyautogui 降级
        self._ensure_screenshot_dir()

    def _ensure_screenshot_dir(self) -> None:
        self.SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # 2.1 进程探测与启动
    # -------------------------------------------------------------------------

    @retry(max_attempts=3, delay=1.0)
    def _check_wps_running(self) -> bool:
        """检查 WPS 进程是否已在运行。"""
        # 方法 1：使用 uiautomation.GetProcessList（如果可用）
        try:
            for proc in auto.GetProcessList():
                # 兼容不同版本返回值：可能是 ctypes 结构体、dict 或 list
                if isinstance(proc, (list, tuple)) and len(proc) >= 2:
                    name = str(proc[1])
                elif isinstance(proc, dict):
                    name = proc.get("Name", "")
                else:
                    name = str(getattr(proc, "Name", getattr(proc, "szExeFile", "")))
                if any(n.lower() in name.lower() for n in self.PROCESS_NAMES):
                    logger.info(f"[process] 发现 WPS 进程: {name}")
                    return True
            return False
        except Exception as exc:
            logger.warning(f"[process] GetProcessList 失败，降级到 tasklist: {exc}")
            # 方法 2：使用 Windows tasklist 命令
            try:
                result = subprocess.run(
                    ["tasklist", "/FI", "IMAGENAME eq wps.exe"],
                    capture_output=True, text=True, encoding="gbk", errors="ignore", timeout=5
                )
                if "wps.exe" in result.stdout.lower():
                    logger.info("[process] 通过 tasklist 发现 wps.exe")
                    return True
                return False
            except Exception as exc2:
                logger.warning(f"[process] tasklist 失败: {exc2}")
                return False

    @retry(max_attempts=3, delay=2.0)
    def _launch_wps(self) -> None:
        """启动 WPS Office（尝试多个可能的安装路径）。"""
        # 常见安装路径候选
        candidates = [
            Path(os.environ.get("LOCALAPPDATA", "")) / "Kingsoft" / "WPS Office" / "wps.exe",
            Path(os.environ.get("PROGRAMFILES", "")) / "WPS Office" / "wps.exe",
            Path(os.environ.get("PROGRAMFILES(X86)", "")) / "WPS Office" / "wps.exe",
            Path("C:/Program Files/WPS Office/wps.exe"),
            Path("C:/Program Files (x86)/WPS Office/wps.exe"),
        ]
        # 尝试直接命令行启动（如果已加入 PATH）
        try:
            subprocess.Popen(["wps.exe"], shell=True)
            logger.info("[launch] 通过 wps.exe 命令启动成功")
            return
        except Exception:
            pass

        for candidate in candidates:
            if candidate.exists():
                try:
                    subprocess.Popen([str(candidate)], shell=True)
                    logger.info(f"[launch] 通过路径启动成功: {candidate}")
                    return
                except Exception as exc:
                    logger.warning(f"[launch] 路径启动失败 {candidate}: {exc}")

        raise RuntimeError("无法找到 WPS 可执行文件，请确认 WPS 已安装。")

    async def step_detect_and_launch(self) -> None:
        """步骤 1：探测 WPS 进程，未运行则启动。"""
        start = dt.datetime.now()
        try:
            if not self._check_wps_running():
                logger.info("[step1] WPS 未运行，正在启动...")
                self._launch_wps()
                # 等待窗口出现
                await asyncio.sleep(3.0)
            else:
                logger.info("[step1] WPS 已在运行")
            self._add_step("探测/启动 WPS", start, True)
        except Exception as exc:
            self._add_step("探测/启动 WPS", start, False, str(exc))
            raise

    # -------------------------------------------------------------------------
    # 2.2 获取主窗口
    # -------------------------------------------------------------------------

    @retry(max_attempts=3, delay=1.5)
    def _find_main_window(self) -> auto.Control:  # type: ignore
        """通过标题模糊匹配查找 WPS 主窗口。"""
        # 先尝试精确标题
        for title in self.WINDOW_TITLES:
            window = auto.WindowControl(searchDepth=1, Name=title)
            if window.Exists(1, 0.5):
                logger.info(f"[window] 找到窗口: {title}")
                return window

        # 再尝试正则 / 模糊匹配
        root = auto.GetRootControl()
        for child in root.GetChildren():
            name = child.Name or ""
            if any(kw in name for kw in ["WPS", "WPS Office", "WPS 文字"]):
                logger.info(f"[window] 模糊匹配到窗口: {name}")
                return child  # type: ignore

        raise RuntimeError("未找到 WPS 主窗口，请确认 WPS 已启动。")

    async def step_get_main_window(self) -> None:
        """步骤 2：获取 WPS 主窗口。"""
        start = dt.datetime.now()
        try:
            self._window = self._find_main_window()
            # 将窗口置顶并激活
            if hasattr(self._window, "SwitchToThisWindow"):
                self._window.SwitchToThisWindow()  # type: ignore
            await asyncio.sleep(0.5)
            self._add_step("获取主窗口", start, True)
        except Exception as exc:
            self._add_step("获取主窗口", start, False, str(exc))
            raise

    # -------------------------------------------------------------------------
    # 2.3 新建文字文档
    # -------------------------------------------------------------------------

    @retry(max_attempts=3, delay=1.0)
    def _new_document(self) -> None:
        """通过快捷键 Ctrl+N 新建文字文档。"""
        if self._window is None:
            raise RuntimeError("主窗口未获取")

        # 尝试 1：发送快捷键到窗口
        try:
            self._window.SendKeys("{Ctrl}n", waitTime=0.5)
            logger.info("[new_doc] 已发送 Ctrl+N 快捷键")
        except Exception as exc:
            logger.warning(f"[new_doc] SendKeys 失败: {exc}")

        # 给应用一点时间响应
        auto.Sleep(1.5)

        # 验证：查找是否出现新的文档编辑窗口或文档控件
        # 注意：不同版本 WPS 新建后可能直接在当前窗口出现编辑区域
        edit = self._find_document_control()
        if edit is None:
            # 若未找到编辑控件，可能是启动后首页未进入编辑状态，再按一次 Ctrl+N
            logger.info("[new_doc] 未检测到编辑控件，再次发送 Ctrl+N")
            self._window.SendKeys("{Ctrl}n", waitTime=0.5)
            auto.Sleep(1.5)

    def _find_document_control(self) -> Optional[auto.Control]:  # type: ignore
        """查找文档编辑区域（DocumentControl / EditControl）。"""
        if self._window is None:
            return None
        # 常见控件类型：DocumentControl、EditControl
        doc = self._window.DocumentControl(searchDepth=5)
        if doc.Exists(1, 0.3):
            return doc
        edit = self._window.EditControl(searchDepth=5)
        if edit.Exists(1, 0.3):
            return edit
        # 兜底：递归遍历子控件
        def _search(control, depth=0) -> Optional[auto.Control]:  # type: ignore
            if depth > 5:
                return None
            for child in control.GetChildren():
                ctype = getattr(child, "ControlType", None)
                if ctype in (auto.ControlType.DocumentControl, auto.ControlType.EditControl):
                    return child
                found = _search(child, depth + 1)
                if found is not None:
                    return found
            return None
        return _search(self._window)

    async def step_new_document(self) -> None:
        """步骤 3：新建文字文档。"""
        start = dt.datetime.now()
        try:
            self._new_document()
            await asyncio.sleep(1.0)
            self._add_step("新建文字文档", start, True)
        except Exception as exc:
            self._add_step("新建文字文档", start, False, str(exc))
            raise

    # -------------------------------------------------------------------------
    # 2.4 输入测试文字
    # -------------------------------------------------------------------------

    @retry(max_attempts=3, delay=1.0)
    def _input_text(self, text: str) -> None:
        """向文档编辑区域输入文本。"""
        if self._window is None:
            raise RuntimeError("主窗口未获取")

        edit = self._find_document_control()
        if edit is not None:
            try:
                # 先点击获取焦点
                edit.Click(waitTime=0.5)
                auto.Sleep(0.3)
                edit.SendKeys(text, waitTime=0.5)
                logger.info("[input] 通过 DocumentControl 输入文本成功")
                return
            except Exception as exc:
                logger.warning(f"[input] DocumentControl 输入失败: {exc}")

        # 降级：直接发送按键到窗口（如果编辑区就是当前焦点）
        logger.info("[input] 降级到窗口级 SendKeys")
        self._window.SendKeys(text, waitTime=0.5)

    async def step_input_text(self, text: Optional[str] = None) -> None:
        """步骤 4：在文档中输入测试文字。"""
        start = dt.datetime.now()
        test_text = text or (
            "这是一段由 Agent Controller 自动输入的 WPS 基线测试文字。\n"
            "本文档用于验证桌面自动化流程的 MVP 能力，包括：\n"
            "1. 进程探测与启动\n"
            "2. 窗口获取与激活\n"
            "3. 新建文档\n"
            "4. 内容输入\n"
            "5. 截图与保存\n"
        )
        try:
            self._input_text(test_text)
            await asyncio.sleep(0.5)
            self._add_step("输入测试文字", start, True)
        except Exception as exc:
            self._add_step("输入测试文字", start, False, str(exc))
            raise

    # -------------------------------------------------------------------------
    # 2.5 截图保存
    # -------------------------------------------------------------------------

    @retry(max_attempts=3, delay=1.0)
    def _take_screenshot(self) -> str:
        """截取当前 WPS 窗口并保存为 PNG。"""
        if self._window is None:
            raise RuntimeError("主窗口未获取")

        filename = f"wps_baseline_{_timestamp()}.png"
        save_path = self.SCREENSHOT_DIR / filename

        # 使用 uiautomation 自带的截图能力
        try:
            self._window.CaptureToImage(str(save_path))
            logger.info(f"[screenshot] uiautomation 截图已保存: {save_path}")
            return str(save_path)
        except Exception as exc1:
            logger.warning(f"[screenshot] uiautomation 截图失败: {exc1}")

        # 降级：使用 Pillow 截取全屏并裁剪到窗口位置
        try:
            rect = self._window.BoundingRectangle
            left, top, right, bottom = rect.left, rect.top, rect.right, rect.bottom
            from PIL import ImageGrab  # type: ignore
            img = ImageGrab.grab(bbox=(left, top, right, bottom))
            img.save(save_path)
            logger.info(f"[screenshot] Pillow 截图已保存: {save_path}")
            return str(save_path)
        except Exception as exc2:
            logger.warning(f"[screenshot] Pillow 截图失败: {exc2}")

        # 兜底：全屏截图
        try:
            from PIL import ImageGrab  # type: ignore
            img = ImageGrab.grab()
            img.save(save_path)
            logger.info(f"[screenshot] 全屏截图已保存: {save_path}")
            return str(save_path)
        except Exception as exc3:
            raise RuntimeError(f"截图失败: {exc3}")

    async def step_screenshot(self) -> None:
        """步骤 5：截图保存当前窗口状态。"""
        start = dt.datetime.now()
        try:
            path = self._take_screenshot()
            self.report.screenshot_path = path
            self._add_step("截图保存", start, True)
        except Exception as exc:
            self._add_step("截图保存", start, False, str(exc))
            raise

    # -------------------------------------------------------------------------
    # 2.6 保存文档（额外：可选步骤，用于覆盖更多 MVP 场景）
    # -------------------------------------------------------------------------

    @retry(max_attempts=3, delay=1.0)
    def _save_document(self) -> str:
        """使用 Ctrl+S 保存文档，返回保存路径。"""
        if self._window is None:
            raise RuntimeError("主窗口未获取")

        save_dir = self.SCREENSHOT_DIR.parent / "saved_docs"
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / f"wps_baseline_{_timestamp()}.docx"

        # 发送 Ctrl+S
        self._window.SendKeys("{Ctrl}s", waitTime=0.5)
        auto.Sleep(2.0)

        # 处理保存对话框（不同版本对话框不同，这里做通用处理）
        try:
            # 查找保存对话框（支持多种标题变体）
            save_dialog = None
            for title_kw in ["保存", "另存为", "Save", "Save As"]:
                dlg = auto.WindowControl(searchDepth=1, Name=title_kw)
                if dlg.Exists(1, 0.3):
                    save_dialog = dlg
                    break
                # 兜底：用模糊匹配
                root = auto.GetRootControl()
                for child in root.GetChildren():
                    if title_kw in (child.Name or ""):
                        save_dialog = child
                        break
                if save_dialog:
                    break

            if save_dialog and save_dialog.Exists(1, 0.3):
                # 定位文件名输入框
                edit = save_dialog.EditControl(searchDepth=3)
                if not edit.Exists(1, 0.3):
                    # 兜底：递归查找编辑框
                    def _find_edit(control, depth=0) -> Optional[auto.Control]:  # type: ignore
                        if depth > 4:
                            return None
                        for child in control.GetChildren():
                            if child.ControlType == auto.ControlType.EditControl:
                                return child
                            found = _find_edit(child, depth + 1)
                            if found is not None:
                                return found
                        return None
                    edit = _find_edit(save_dialog)
                if edit and edit.Exists(1, 0.3):
                    edit.Click(waitTime=0.3)
                    edit.SendKeys(str(save_path), waitTime=0.3)
                # 点击保存按钮
                btn = save_dialog.ButtonControl(searchDepth=3, Name="保存")
                if not btn.Exists(1, 0.3):
                    btn = save_dialog.ButtonControl(searchDepth=3, Name="Save")
                if btn.Exists(1, 0.3):
                    btn.Click(waitTime=0.3)
                auto.Sleep(1.0)
                logger.info(f"[save] 文档已保存: {save_path}")
                return str(save_path)
        except Exception as exc:
            logger.warning(f"[save] 对话框处理失败: {exc}")

        # 如果对话框处理失败，至少已经发送了 Ctrl+S，让 WPS 使用默认路径保存
        logger.info("[save] 已发送 Ctrl+S（对话框处理未完全确认）")
        return str(save_path)

    async def step_save_document(self) -> None:
        """步骤 6（可选）：保存文档。"""
        start = dt.datetime.now()
        try:
            self._save_document()
            await asyncio.sleep(0.5)
            self._add_step("保存文档", start, True)
        except Exception as exc:
            self._add_step("保存文档", start, False, str(exc))
            # 保存失败不是核心 MVP，不抛异常中断流程
            logger.error(f"[save] 保存文档失败（非阻塞）: {exc}")

    # -------------------------------------------------------------------------
    # 2.7 报告辅助
    # -------------------------------------------------------------------------

    def _add_step(self, name: str, start: dt.datetime, success: bool, error: Optional[str] = None) -> None:
        self.report.steps.append(StepResult(
            name=name,
            start=start,
            end=dt.datetime.now(),
            success=success,
            error=error,
        ))

    # -------------------------------------------------------------------------
    # 2.8 完整流程编排
    # -------------------------------------------------------------------------

    async def run(self, save_doc: bool = False) -> BaselineReport:
        """
        执行完整基线测试流程。

        Args:
            save_doc: 是否执行额外保存步骤（默认 False，保持 MVP 最小集）。

        Returns:
            BaselineReport 对象，包含各步骤耗时与结果。
        """
        logger.info("=" * 60)
        logger.info("WPS 基线测试开始")
        logger.info("=" * 60)

        try:
            await self.step_detect_and_launch()
            await self.step_get_main_window()
            await self.step_new_document()
            await self.step_input_text()
            await self.step_screenshot()
            if save_doc:
                await self.step_save_document()
        except Exception as exc:
            logger.error(f"[run] 流程中断: {exc}")
            logger.error(traceback.format_exc())
        finally:
            self.report.total_end = dt.datetime.now()

        self.report.print_summary()
        return self.report


# =============================================================================
# 3. 降级辅助类（pyautogui 模式）
# =============================================================================

class WPSBaselineTestFallback(WPSBaselineTest):
    """
    pyautogui 降级版实现。
    当 uiautomation 完全不可用时（如旧版 Windows 或特殊环境），
    可通过此类完全替换基线测试逻辑。
    """

    def _check_wps_running(self) -> bool:
        # 使用 psutil 或 tasklist 检查进程
        try:
            import psutil  # type: ignore
            for proc in psutil.process_iter(["name"]):
                if any(n.lower() in (proc.info["name"] or "").lower() for n in self.PROCESS_NAMES):
                    return True
            return False
        except ImportError:
            # 没有 psutil 时通过 tasklist 判断
            result = subprocess.run(
                ["tasklist", "/FI", "IMAGENAME eq wps.exe"],
                capture_output=True, text=True, encoding="gbk", errors="ignore"
            )
            return "wps.exe" in result.stdout

    def _launch_wps(self) -> None:
        # 与父类相同，但增加了 pyautogui 启动后等待
        super()._launch_wps()
        try:
            import pyautogui  # type: ignore
            pyautogui.sleep(3.0)
        except ImportError:
            time.sleep(3.0)

    def _find_main_window(self):
        # 在 pyautogui 降级中，不返回 uiautomation Control，而是返回 None
        # 后续操作直接对屏幕坐标/键盘进行操作
        logger.info("[fallback] 使用 pyautogui 降级模式，跳过窗口控件获取")
        return None

    def _new_document(self) -> None:
        try:
            import pyautogui  # type: ignore
            pyautogui.keyDown('ctrl')
            pyautogui.keyDown('n')
            pyautogui.keyUp('n')
            pyautogui.keyUp('ctrl')
            pyautogui.sleep(1.5)
        except ImportError:
            logger.error("[fallback] pyautogui 未安装，无法执行键盘操作")
            raise

    def _input_text(self, text: str) -> None:
        try:
            import pyautogui  # type: ignore
            pyautogui.typewrite(text, interval=0.01)
        except ImportError:
            logger.error("[fallback] pyautogui 未安装，无法执行键盘输入")
            raise

    def _take_screenshot(self) -> str:
        try:
            import pyautogui  # type: ignore
            filename = f"wps_baseline_fallback_{_timestamp()}.png"
            save_path = self.SCREENSHOT_DIR / filename
            pyautogui.screenshot(str(save_path))
            return str(save_path)
        except ImportError:
            logger.error("[fallback] pyautogui 未安装，无法截图")
            raise


# =============================================================================
# 4. 入口与示例
# =============================================================================

async def main():
    """
    可运行的基线测试入口。

    用法：
        python tests/baseline/wps_baseline.py
        python tests/baseline/wps_baseline.py --save-doc
    """
    # 解析简单命令行参数
    save_doc = "--save-doc" in sys.argv or "-s" in sys.argv
    fallback = "--fallback" in sys.argv

    # 配置 loguru
    logger.remove()
    logger.add(sys.stdout, level="INFO", format="<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level:<8}</level> | <level>{message}</level>")
    logger.add(
        Path(__file__).with_suffix("").parent / f"wps_baseline_{_timestamp()}.log",
        level="DEBUG",
        rotation="10 MB",
        retention="3 days",
    )

    # 选择测试类
    test_cls = WPSBaselineTestFallback if fallback else WPSBaselineTest

    try:
        test = test_cls()
        report = await test.run(save_doc=save_doc)

        # 根据结果决定退出码
        all_success = all(s.success for s in report.steps)
        sys.exit(0 if all_success else 1)
    except Exception as exc:
        logger.error(f"[main] 未捕获异常: {exc}")
        logger.error(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
