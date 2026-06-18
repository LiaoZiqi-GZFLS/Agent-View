from smolagents import Tool

from agent_controller.action.executor import ActionExecutor

# Shared executor instance: actions are stateless w.r.t. each other, and a
# single instance avoids re-configuring pyautogui in every tool.
_EXECUTOR = ActionExecutor()


class ScreenshotTool(Tool):
    name = "screenshot"
    description = "截取当前屏幕并返回带 ID 的文本化元素列表。"
    inputs = {}
    output_type = "string"

    def forward(self) -> str:
        from agent_controller.perception import perceive_screen

        return perceive_screen()


class ClickTool(Tool):
    name = "click"
    description = "点击屏幕上的目标元素或坐标。"
    inputs = {
        "target": {
            "type": "string",
            "description": "元素 ID、文本标签或 x,y 坐标",
        }
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = _EXECUTOR

    def forward(self, target: str) -> str:
        from agent_controller.perception import get_screen_representation

        rep = get_screen_representation()
        resolved = rep.resolve(target)
        if resolved is None:
            return f"Error: could not resolve target '{target}'"
        x, y, w, h = resolved.element.bbox
        cx = x + w // 2
        cy = y + h // 2
        self.executor.click(cx, cy)
        return f"Clicked target '{target}' at ({cx}, {cy})"


class TypeTool(Tool):
    name = "type"
    description = "在目标元素处点击聚焦后输入文本。"
    inputs = {
        "target": {
            "type": "string",
            "description": "元素 ID、文本标签或 x,y 坐标",
        },
        "text": {
            "type": "string",
            "description": "要输入的文本",
        },
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = _EXECUTOR

    def forward(self, target: str, text: str) -> str:
        from agent_controller.perception import get_screen_representation

        rep = get_screen_representation()
        resolved = rep.resolve(target)
        if resolved is None:
            return f"Error: could not resolve target '{target}'"
        x, y, w, h = resolved.element.bbox
        cx = x + w // 2
        cy = y + h // 2
        self.executor.click(cx, cy)
        self.executor.type_text(text)
        return f"Typed '{text}' into target '{target}' at ({cx}, {cy})"


class PressTool(Tool):
    name = "press"
    description = "按下单个按键或组合键（如 ctrl+c）。"
    inputs = {
        "key": {
            "type": "string",
            "description": "按键名称，组合键用 + 分隔，如 'ctrl+c'",
        }
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = _EXECUTOR

    def forward(self, key: str) -> str:
        if "+" in key:
            keys = [k.strip() for k in key.split("+")]
            self.executor.hotkey(keys)
        else:
            self.executor.press_key(key)
        return f"Pressed key '{key}'"


class LaunchAppTool(Tool):
    name = "launch_app"
    description = "启动指定应用程序。"
    inputs = {
        "app_name": {
            "type": "string",
            "description": "应用程序名称或路径",
        }
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = _EXECUTOR

    def forward(self, app_name: str) -> str:
        self.executor.launch_app(app_name)
        return f"Launched application '{app_name}'"
