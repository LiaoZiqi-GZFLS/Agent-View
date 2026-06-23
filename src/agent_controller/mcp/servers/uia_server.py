"""Windows UI Automation MCP server exposing accessibility-tree driven tools."""
import asyncio
import hashlib
import sys
from typing import Any, Dict, List, Optional

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

if sys.platform != "win32":
    uiautomation = None
else:
    import uiautomation as uiautomation

server = Server("agent-controller-uia")


def _element_id(element) -> str:
    key = f"{element.Name}|{element.ClassName}|{element.AutomationId}|{element.BoundingRectangle}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def _is_actionable(element) -> bool:
    patterns = ["InvokePattern", "ValuePattern", "SelectionItemPattern", "ExpandCollapsePattern", "ScrollPattern"]
    for p in patterns:
        try:
            if getattr(element, f"Get{p}")() is not None:
                return True
        except (AttributeError, TypeError):
            continue
    return False


def _serialize_tree(element, depth: int = 0, max_depth: int = 12, max_nodes: int = 400) -> List[Dict[str, Any]]:
    result = []
    stack = [(element, 0)]
    while stack and len(result) < max_nodes:
        current, d = stack.pop()
        if d > max_depth:
            continue
        if current.IsOffscreen and not _is_actionable(current):
            continue
        eid = _element_id(current)
        node = {
            "id": eid,
            "name": current.Name,
            "control_type": current.ControlTypeName,
            "class_name": current.ClassName,
            "automation_id": current.AutomationId,
            "rect": current.BoundingRectangle,
            "actionable": _is_actionable(current),
            "depth": d,
        }
        result.append(node)
        children = current.GetChildren()
        for child in reversed(children):
            stack.append((child, d + 1))
    return result


@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(name="uia_dump_tree", description="Dump pruned UIA tree of active/specific window", inputSchema={"type": "object", "properties": {"app_name": {"type": "string"}, "max_depth": {"type": "integer"}}}),
        Tool(name="uia_click", description="Invoke-click element by id", inputSchema={"type": "object", "properties": {"element_id": {"type": "string"}}, "required": ["element_id"]}),
        Tool(name="uia_type", description="Set value of edit element by id", inputSchema={"type": "object", "properties": {"element_id": {"type": "string"}, "text": {"type": "string"}}, "required": ["element_id", "text"]}),
        Tool(name="uia_get_value", description="Get value of element by id", inputSchema={"type": "object", "properties": {"element_id": {"type": "string"}}, "required": ["element_id"]}),
        Tool(name="uia_set_value", description="Set value of element by id", inputSchema={"type": "object", "properties": {"element_id": {"type": "string"}, "value": {"type": "string"}}, "required": ["element_id", "value"]}),
        Tool(name="uia_select", description="Select element by id", inputSchema={"type": "object", "properties": {"element_id": {"type": "string"}}, "required": ["element_id"]}),
        Tool(name="uia_expand", description="Expand/collapse element by id", inputSchema={"type": "object", "properties": {"element_id": {"type": "string"}}, "required": ["element_id"]}),
        Tool(name="uia_send_keys", description="Send shortcut keys", inputSchema={"type": "object", "properties": {"keys": {"type": "string"}}, "required": ["keys"]}),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: Dict[str, Any]):
    try:
        if sys.platform != "win32":
            return [TextContent(type="text", text="UIA server only supports Windows")]
        result = await _dispatch(name, arguments)
        return [TextContent(type="text", text=str(result))]
    except Exception as exc:  # noqa: BLE001
        return [TextContent(type="text", text=f"Error: {exc}")]


async def _dispatch(name: str, args: Dict[str, Any]):
    if name == "uia_dump_tree":
        root = _get_root(args.get("app_name"))
        nodes = _serialize_tree(root, max_depth=args.get("max_depth", 12))
        lines = [f"[{'*' * (n['depth'] + 1)}] {n['id']} {n['control_type']} '{n['name']}' actionable={n['actionable']} rect={n['rect']}" for n in nodes]
        return "\n".join(lines)

    if name == "uia_send_keys":
        uiautomation.SendKeys(args["keys"])
        return f"Sent keys '{args['keys']}'"

    # Validate tool name before attempting element lookup
    element_tools = {"uia_click", "uia_type", "uia_get_value", "uia_set_value", "uia_select", "uia_expand"}
    if name not in element_tools:
        raise RuntimeError(f"Unknown tool: {name}")

    eid = args.get("element_id")
    root = _get_root()
    element = _find_element_by_id(root, eid)
    if element is None:
        raise RuntimeError(f"Element not found: {eid}")

    if name == "uia_click":
        pattern = element.GetInvokePattern()
        if pattern is None:
            raise RuntimeError("Element is not invokable")
        pattern.Invoke()
        return f"Invoked {eid}"

    if name == "uia_type":
        pattern = element.GetValuePattern()
        if pattern is None:
            raise RuntimeError("Element does not support ValuePattern")
        pattern.SetValue(args["text"])
        return f"Set value on {eid}"

    if name == "uia_get_value":
        pattern = element.GetValuePattern()
        if pattern is None:
            raise RuntimeError("Element does not support ValuePattern")
        return pattern.CurrentValue()

    if name == "uia_set_value":
        pattern = element.GetValuePattern()
        if pattern is None:
            raise RuntimeError("Element does not support ValuePattern")
        pattern.SetValue(args["value"])
        return f"Set value on {eid}"

    if name == "uia_select":
        pattern = element.GetSelectionItemPattern()
        if pattern is None:
            raise RuntimeError("Element does not support SelectionItemPattern")
        pattern.Select()
        return f"Selected {eid}"

    if name == "uia_expand":
        pattern = element.GetExpandCollapsePattern()
        if pattern is None:
            raise RuntimeError("Element does not support ExpandCollapsePattern")
        pattern.Expand()
        return f"Expanded {eid}"

    raise RuntimeError(f"Unknown tool: {name}")


def _get_root(app_name: Optional[str] = None):
    if app_name:
        window = uiautomation.WindowControl(searchDepth=1, Name=app_name)
        if not window.Exists(0):
            raise RuntimeError(f"Window not found: {app_name}")
        return window
    root = uiautomation.GetForegroundControl()
    if root is None:
        raise RuntimeError("No foreground window found")
    return root


def _find_element_by_id(root, eid: str):
    stack = [root]
    while stack:
        current = stack.pop()
        if _element_id(current) == eid:
            return current
        stack.extend(current.GetChildren())
    return None


async def main():
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
