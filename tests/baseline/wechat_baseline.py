#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
wechat_baseline.py
微信客户端基线自动化测试脚本

目标：验证能否通过 UI 自动化探测微信窗口、定位搜索框并执行搜索操作。
本脚本仅执行「搜索」操作，绝不执行发送消息、关注等可能产生实际影响的交互。

技术栈：
    - 首选：uiautomation（Windows UIAutomation 封装）
    - 降级：pyautogui（图像/坐标级自动化）

安全与合规：
    - 操作间隔 >= 1 秒，模拟人类节奏，避免触发微信反自动化检测
    - 每个操作最多重试 3 次
    - 仅用于本地基线测试，不对外发消息
"""

from __future__ import annotations

import asyncio
import functools
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Coroutine, Optional

# ──────────────────────────────────────────────────────────────
# 1. 依赖检测与自动安装（首选 uiautomation，降级 pyautogui）
# ──────────────────────────────────────────────────────────────

def _ensure_dependencies() -> None:
    """尝试导入 uiautomation，缺失时尝试自动安装，最终检测降级库。"""
    global _HAS_UIAUTOMATION, _HAS_PYAUTOGUI, _UIA, _PYA

    _HAS_UIAUTOMATION = False
    _HAS_PYAUTOGUI = False
    _UIA = None
    _PYA = None

    # 1) 尝试 uiautomation
    try:
        import uiautomation as auto
        _HAS_UIAUTOMATION = True
        _UIA = auto
        print(f"[SETUP] uiautomation 已加载，版本特性可用。")
    except ImportError:
        print("[WARN] uiautomation 未安装，尝试自动安装...")
        try:
            import subprocess  # noqa: I001
            subprocess.check_call([sys.executable, "-m", "pip", "install", "uiautomation", "-q"])
            import uiautomation as auto
            _HAS_UIAUTOMATION = True
            _UIA = auto
            print("[SETUP] uiautomation 自动安装成功。")
        except Exception as e:
            print(f"[WARN] uiautomation 自动安装失败：{e}")

    # 2) 降级库 pyautogui（截图用，即使 uiautomation 可用也备用）
    try:
        import pyautogui as pya
        _HAS_PYAUTOGUI = True
        _PYA = pya
    except ImportError:
        print("[WARN] pyautogui 未安装，截图降级功能不可用。")


_ensure_dependencies()

# ──────────────────────────────────────────────────────────────
# 2. 日志配置
# ──────────────────────────────────────────────────────────────

def _init_logging() -> logging.Logger:
    logger = logging.getLogger("wechat_baseline")
    logger.setLevel(logging.DEBUG)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(logging.DEBUG)
        fmt = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger

LOGGER = _init_logging()

# ──────────────────────────────────────────────────────────────
# 3. 工具装饰器/辅助函数
# ──────────────────────────────────────────────────────────────

HUMAN_DELAY = 1.0  # 操作间最小人类节奏（秒）
MAX_RETRIES = 3    # 失败重试次数


def _human_pause(delay: float = HUMAN_DELAY) -> None:
    """模拟人类操作间隔，防止被反自动化检测。"""
    time.sleep(delay)


async def _ahuman_pause(delay: float = HUMAN_DELAY) -> None:
    """异步版人类停顿。"""
    await asyncio.sleep(delay)


T = Callable[..., Any]


def _sync_to_async(fn: T) -> Callable[..., Coroutine[Any, Any, Any]]:
    """将同步阻塞函数投递到线程池，使其可 await。"""
    @functools.wraps(fn)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, functools.partial(fn, *args, **kwargs))
    return wrapper


def _retry_sync(max_attempts: int = MAX_RETRIES, delay: float = HUMAN_DELAY):
    """同步函数重试装饰器。"""
    def decorator(fn: T) -> T:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            last_exc: Optional[Exception] = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except Exception as exc:
                    last_exc = exc
                    LOGGER.warning(f"[RETRY] {fn.__name__} 第 {attempt}/{max_attempts} 次失败：{exc}")
                    if attempt < max_attempts:
                        time.sleep(delay)
            raise last_exc from None
        return wrapper
    return decorator


def _retry_async(max_attempts: int = MAX_RETRIES, delay: float = HUMAN_DELAY):
    """异步函数重试装饰器。"""
    def decorator(fn: Callable[..., Coroutine[Any, Any, Any]]):
        @functools.wraps(fn)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            last_exc: Optional[Exception] = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return await fn(*args, **kwargs)
                except Exception as exc:
                    last_exc = exc
                    LOGGER.warning(f"[RETRY] {fn.__name__} 第 {attempt}/{max_attempts} 次失败：{exc}")
                    if attempt < max_attempts:
                        await asyncio.sleep(delay)
            raise last_exc from None
        return wrapper
    return decorator


# ──────────────────────────────────────────────────────────────
# 4. 数据模型：耗时统计
# ──────────────────────────────────────────────────────────────

@dataclass
class TimingRecord:
    step_name: str
    started_at: datetime = field(default_factory=datetime.now)
    ended_at: Optional[datetime] = None
    duration_ms: int = 0
    success: bool = False
    error_message: Optional[str] = None

    def finish(self, success: bool = True, error: Optional[str] = None) -> None:
        self.ended_at = datetime.now()
        self.duration_ms = int((self.ended_at - self.started_at).total_seconds() * 1000)
        self.success = success
        self.error_message = error


class TimingCollector:
    def __init__(self) -> None:
        self.records: list[TimingRecord] = []

    def start(self, step_name: str) -> TimingRecord:
        rec = TimingRecord(step_name=step_name)
        self.records.append(rec)
        LOGGER.info(f"[STEP START] {step_name} — {rec.started_at.strftime('%H:%M:%S.%f')[:-3]}")
        return rec

    def summary(self) -> str:
        lines = ["\n" + "=" * 60, " 执行耗时统计 ", "=" * 60]
        total = 0
        for rec in self.records:
            status = "✅ 成功" if rec.success else "❌ 失败"
            lines.append(f"  {rec.step_name:<30} {rec.duration_ms:>6} ms   {status}")
            if rec.duration_ms:
                total += rec.duration_ms
        lines.append("-" * 60)
        lines.append(f"  {'总计':<30} {total:>6} ms")
        lines.append("=" * 60)
        return "\n".join(lines)


# ──────────────────────────────────────────────────────────────
# 5. 核心测试类
# ──────────────────────────────────────────────────────────────

class WeChatBaselineTester:
    """
    微信客户端基线测试器。

    职责范围（严格限制）：
        1. 探测微信进程 / 窗口
        2. 定位顶部搜索框
        3. 输入关键词（不触发 Enter/不执行关注/不发送消息）
        4. 截图保存当前状态

    不执行：关注、发消息、朋友圈操作等任何可能影响账号或社交关系的动作。
    """

    def __init__(self, screenshot_dir: Optional[str] = None) -> None:
        self.collector = TimingCollector()
        self.window: Optional[Any] = None  # uiautomation WindowControl
        self.search_box: Optional[Any] = None

        # 截图保存目录
        if screenshot_dir is None:
            script_dir = Path(__file__).parent.resolve()
            self.screenshot_dir = script_dir / "screenshots"
        else:
            self.screenshot_dir = Path(screenshot_dir)
        self.screenshot_dir.mkdir(parents=True, exist_ok=True)

    # ─────────────────────────
    # 5.1 探测微信进程
    # ─────────────────────────
    @_sync_to_async
    def _detect_process_sync(self) -> bool:
        """同步实现：检查 WeChat.exe 进程是否存在。"""
        import psutil  # 延迟导入，确保已安装则使用
        for proc in psutil.process_iter(["name"]):
            if proc.info["name"] and proc.info["name"].lower() in ("wechat.exe", "wechat"):
                LOGGER.info(f"[PROCESS] 发现微信进程 PID={proc.pid}")
                return True
        return False

    async def detect_process(self) -> bool:
        """异步入口：探测微信是否运行。未运行则提示用户手动启动。"""
        rec = self.collector.start("detect_process")
        found = False

        # 先尝试 psutil（若未安装则忽略）
        try:
            found = await self._detect_process_sync()
        except ImportError:
            LOGGER.info("[INFO] psutil 未安装，跳过进程级探测，直接进入窗口探测。")
        except Exception as exc:
            LOGGER.warning(f"[WARN] 进程探测异常：{exc}")

        # 无论进程级结果，都尝试窗口级探测（微信可能无独立进程名或权限限制）
        if not found:
            LOGGER.info("[INFO] 未通过进程列表发现微信，将尝试直接定位窗口。")

        rec.finish(success=True)
        return True  # 即使没找到进程，也允许后续尝试窗口级 fallback

    # ─────────────────────────
    # 5.2 获取微信主窗口
    # ─────────────────────────
    @_sync_to_async
    def _get_main_window_sync(self) -> Any:
        """同步实现：通过 uiautomation 查找微信主窗口。"""
        if not _HAS_UIAUTOMATION:
            raise RuntimeError("uiautomation 不可用，无法获取微信窗口。")

        auto = _UIA
        # 微信主窗口标题通常为"微信"；类名在不同版本可能不同，故优先用 Name
        candidates = [
            {"searchDepth": 1, "Name": "微信", "ClassName": "WeChatMainWndForPC"},
            {"searchDepth": 1, "Name": "微信"},
            {"searchDepth": 2, "Name": "微信"},
            {"searchDepth": 1, "Name": "WeChat"},
            {"searchDepth": 1, "ClassName": "WeChatMainWndForPC"},
        ]

        for i, kwargs in enumerate(candidates, 1):
            LOGGER.info(f"[WINDOW] 尝试策略 {i}/{len(candidates)}: {kwargs}")
            try:
                window = auto.WindowControl(**kwargs)
                if window.Exists(timeout=2):
                    # 激活窗口，确保前台可见
                    window.SwitchToThisWindow(waitTime=1)
                    LOGGER.info(f"[WINDOW] 成功获取微信主窗口 — Name='{window.Name}' Handle={window.NativeWindowHandle}")
                    return window
            except Exception as exc:
                LOGGER.debug(f"[WINDOW] 策略 {i} 失败：{exc}")
            time.sleep(0.5)

        raise RuntimeError("无法定位微信主窗口，请确认微信已启动且未被最小化到托盘。")

    @_retry_async(max_attempts=MAX_RETRIES, delay=HUMAN_DELAY)
    async def get_main_window(self) -> Any:
        """异步入口：获取微信主窗口，带重试。"""
        rec = self.collector.start("get_main_window")
        try:
            self.window = await self._get_main_window_sync()
            rec.finish(success=True)
            return self.window
        except Exception as exc:
            rec.finish(success=False, error=str(exc))
            raise

    # ─────────────────────────
    # 5.3 定位搜索框
    # ─────────────────────────
    @_sync_to_async
    def _find_search_box_sync(self) -> Any:
        """同步实现：在主窗口内定位顶部搜索框。"""
        if self.window is None:
            raise RuntimeError("主窗口未获取，无法定位搜索框。")
        if not _HAS_UIAUTOMATION:
            raise RuntimeError("uiautomation 不可用。")

        auto = _UIA
        window = self.window

        # 微信搜索框通常是 EditControl，Name 可能为"搜索"或空文本
        # 策略：优先 Name，再尝试 AutomationId / ClassName / 索引
        strategies = [
            {"searchDepth": 3, "Name": "搜索"},
            {"searchDepth": 4, "Name": "搜索"},
            {"searchDepth": 3, "ControlType": auto.ControlType.EditControl},
            {"searchDepth": 5, "ControlType": auto.ControlType.EditControl},
            {"searchDepth": 3, "ClassName": "Edit"},
            # 兜底：遍历前几个 EditControl，取最上方（y 最小）的
        ]

        for i, kwargs in enumerate(strategies, 1):
            LOGGER.info(f"[SEARCH] 尝试定位搜索框策略 {i}/{len(strategies)}: {kwargs}")
            try:
                edit = window.EditControl(**kwargs)
                if edit.Exists(timeout=2):
                    LOGGER.info(f"[SEARCH] 成功定位搜索框 — Name='{edit.Name}' BoundingRect={edit.BoundingRectangle}")
                    return edit
            except Exception as exc:
                LOGGER.debug(f"[SEARCH] 策略 {i} 失败：{exc}")
            time.sleep(0.5)

        # 兜底策略：枚举所有 EditControl，取 y 坐标最小的（通常顶部搜索框在最上方）
        LOGGER.info("[SEARCH] 启用兜底策略：枚举所有 EditControl 取最上方...")
        edits = window.GetChildren(controlType=auto.ControlType.EditControl)
        if edits:
            top_edit = min(edits, key=lambda e: (e.BoundingRectangle[1] if e.BoundingRectangle else float('inf')))
            LOGGER.info(f"[SEARCH] 兜底选中搜索框 — Name='{top_edit.Name}' Rect={top_edit.BoundingRectangle}")
            return top_edit

        raise RuntimeError("无法定位微信搜索框，请检查微信版本或 UI 布局。")

    @_retry_async(max_attempts=MAX_RETRIES, delay=HUMAN_DELAY)
    async def find_search_box(self) -> Any:
        """异步入口：定位搜索框，带重试。"""
        rec = self.collector.start("find_search_box")
        try:
            self.search_box = await self._find_search_box_sync()
            rec.finish(success=True)
            return self.search_box
        except Exception as exc:
            rec.finish(success=False, error=str(exc))
            raise

    # ─────────────────────────
    # 5.4 输入搜索关键词
    # ─────────────────────────
    @_sync_to_async
    def _input_keyword_sync(self, keyword: str) -> None:
        """同步实现：点击搜索框并输入关键词。"""
        if self.search_box is None:
            raise RuntimeError("搜索框未定位。")

        box = self.search_box
        LOGGER.info(f"[INPUT] 点击搜索框...")
        box.Click(waitTime=1)
        _human_pause(0.5)

        LOGGER.info(f"[INPUT] 清空旧内容并输入关键词：'{keyword}'")
        # 先尝试清空（Ctrl+A + Delete）
        box.SendKeys("{Ctrl}a{Delete}", waitTime=0.5)
        _human_pause(0.3)

        # 逐字输入模拟人类节奏，降低被检测风险
        for ch in keyword:
            box.SendKeys(ch, waitTime=0.05)
            time.sleep(0.05)

        _human_pause(1.0)
        LOGGER.info(f"[INPUT] 关键词输入完成：'{keyword}'")

    @_retry_async(max_attempts=MAX_RETRIES, delay=HUMAN_DELAY)
    async def input_keyword(self, keyword: str) -> None:
        """异步入口：输入搜索关键词，带重试。"""
        rec = self.collector.start("input_keyword")
        try:
            await self._input_keyword_sync(keyword)
            rec.finish(success=True)
        except Exception as exc:
            rec.finish(success=False, error=str(exc))
            raise

    # ─────────────────────────
    # 5.5 截图保存当前窗口状态
    # ─────────────────────────
    @_sync_to_async
    def _take_screenshot_sync(self, label: str) -> str:
        """同步实现：截取当前微信窗口或全屏并保存为 PNG。"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filename = f"wechat_{label}_{timestamp}.png"
        filepath = self.screenshot_dir / filename

        # 首选：uiautomation 窗口级截图（最精确）
        if self.window is not None and _HAS_UIAUTOMATION:
            try:
                self.window.CaptureToImage(filepath=str(filepath))
                LOGGER.info(f"[SCREENSHOT] 窗口截图已保存：{filepath}")
                return str(filepath)
            except Exception as exc:
                LOGGER.warning(f"[SCREENSHOT] uiautomation 截图失败：{exc}，尝试降级...")

        # 降级：pyautogui 全屏截图
        if _HAS_PYAUTOGUI:
            try:
                img = _PYA.screenshot()
                img.save(filepath)
                LOGGER.info(f"[SCREENSHOT] 全屏截图已保存（pyautogui 降级）：{filepath}")
                return str(filepath)
            except Exception as exc:
                LOGGER.warning(f"[SCREENSHOT] pyautogui 截图失败：{exc}")

        raise RuntimeError("所有截图方式均失败，请检查 uiautomation/pyautogui 安装状态。")

    @_retry_async(max_attempts=MAX_RETRIES, delay=HUMAN_DELAY)
    async def take_screenshot(self, label: str) -> str:
        """异步入口：截图，带重试。"""
        rec = self.collector.start(f"take_screenshot_{label}")
        try:
            path = await self._take_screenshot_sync(label)
            rec.finish(success=True)
            return path
        except Exception as exc:
            rec.finish(success=False, error=str(exc))
            raise

    # ─────────────────────────
    # 5.6 主流程编排
    # ─────────────────────────
    async def run(self, keyword: str = "测试") -> bool:
        """
        执行完整基线测试流程。

        Args:
            keyword: 要输入的搜索关键词（默认"测试"）。

        Returns:
            bool: 流程是否成功完成。
        """
        overall_rec = self.collector.start("overall_run")
        LOGGER.info("=" * 60)
        LOGGER.info(" 微信基线测试开始")
        LOGGER.info(f" 目标：探测窗口 → 定位搜索框 → 输入「{keyword}」 → 截图")
        LOGGER.info("=" * 60)

        try:
            # 1) 探测进程（软检查，不阻断）
            await self.detect_process()
            await _ahuman_pause(1.0)

            # 2) 获取主窗口
            await self.get_main_window()
            await _ahuman_pause(1.0)

            # 3) 截图「窗口已获取」状态
            await self.take_screenshot("step2_window_ready")
            await _ahuman_pause(1.0)

            # 4) 定位搜索框
            await self.find_search_box()
            await _ahuman_pause(1.0)

            # 5) 截图「搜索框已定位」状态
            await self.take_screenshot("step3_search_box_ready")
            await _ahuman_pause(1.0)

            # 6) 输入关键词（核心基线验证点）
            await self.input_keyword(keyword)
            await _ahuman_pause(1.0)

            # 7) 截图「已输入关键词」状态（最终验证）
            await self.take_screenshot("step4_keyword_input")
            await _ahuman_pause(1.0)

            overall_rec.finish(success=True)
            LOGGER.info("[SUCCESS] 微信基线测试全部步骤完成！")
            return True

        except Exception as exc:
            overall_rec.finish(success=False, error=str(exc))
            LOGGER.error(f"[FAIL] 微信基线测试中断：{exc}")
            # 异常时仍尝试截图保存现场
            try:
                await self.take_screenshot("error_state")
            except Exception:
                pass
            return False

        finally:
            LOGGER.info(self.collector.summary())


# ──────────────────────────────────────────────────────────────
# 6. 可运行示例（__main__）
# ──────────────────────────────────────────────────────────────

async def main_async() -> None:
    """异步入口：可在事件循环中直接运行。"""
    tester = WeChatBaselineTester()
    success = await tester.run(keyword="测试")
    sys.exit(0 if success else 1)


def main_sync() -> None:
    """同步入口：为不支持 async 的场景提供兼容。"""
    try:
        asyncio.run(main_async())
    except KeyboardInterrupt:
        LOGGER.info("[EXIT] 用户中断（Ctrl+C）。")
        sys.exit(130)


if __name__ == "__main__":
    main_sync()
