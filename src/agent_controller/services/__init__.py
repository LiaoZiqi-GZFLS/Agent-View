"""Agent-Controller peripheral services package."""
from agent_controller.services.registry import ServiceRegistry, ServiceUnavailableError
from agent_controller.services.utils import find_service_python, service_venv_dir

__all__ = [
    "ServiceRegistry",
    "ServiceUnavailableError",
    "find_service_python",
    "service_venv_dir",
    "register_builtin_services",
]


def register_builtin_services() -> None:
    from agent_controller.services.perception_ocr import register as register_perception_ocr
    from agent_controller.services.perception_detect import register as register_perception_detect
    from agent_controller.services.vision import register as register_vision
    register_perception_ocr()
    register_perception_detect()
    register_vision()
