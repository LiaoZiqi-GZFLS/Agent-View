"""Skill discovery, registration, and invocation."""
import importlib
import importlib.util
import inspect
import pkgutil
from pathlib import Path
from typing import Dict, List, Optional

from agent_controller.config import settings
from agent_controller.skills.base import Skill, SkillResult


class SkillRegistry:
    """Registry that loads built-in skills and optional user-provided skill paths."""

    def __init__(self, extra_paths: Optional[List[str]] = None):
        self._skills: Dict[str, Skill] = {}
        self._load_builtin()
        for p in extra_paths or []:
            if p.strip():
                self._load_from_path(p.strip())

    def _load_builtin(self) -> None:
        from agent_controller.skills import builtin
        prefix = builtin.__name__ + "."
        for importer, modname, ispkg in pkgutil.iter_modules(builtin.__path__, prefix):
            try:
                module = importlib.import_module(modname)
            except Exception:  # noqa: BLE001
                continue
            self._load_skills_from_module(module)

    def _load_from_path(self, path: str) -> None:
        p = Path(path)
        if p.is_dir():
            for py_file in p.glob("*.py"):
                spec = importlib.util.spec_from_file_location(py_file.stem, py_file)
                if spec is None or spec.loader is None:
                    continue
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                self._load_skills_from_module(module)
        else:
            try:
                module = importlib.import_module(path)
                self._load_skills_from_module(module)
            except Exception:  # noqa: BLE001
                pass

    def _load_skills_from_module(self, module) -> None:
        for _name, obj in inspect.getmembers(module, inspect.isclass):
            if issubclass(obj, Skill) and obj is not Skill and obj.name:
                self.register(obj())

    def register(self, skill: Skill) -> None:
        self._skills[skill.name] = skill

    def get(self, name: str) -> Optional[Skill]:
        return self._skills.get(name)

    def list(self) -> List[Dict[str, any]]:
        return [
            {
                "name": s.name,
                "description": s.description,
                "parameters": s.parameters or {"type": "object", "properties": {}},
            }
            for s in self._skills.values()
        ]

    def invoke(self, name: str, args: Dict[str, any]) -> SkillResult:
        skill = self.get(name)
        if skill is None:
            return SkillResult(success=False, output=f"Skill '{name}' not found")
        try:
            return skill.run(args or {})
        except Exception as e:  # noqa: BLE001
            return SkillResult(success=False, output=f"Error invoking skill '{name}': {e}")
