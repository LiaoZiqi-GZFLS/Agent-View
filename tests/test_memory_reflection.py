from agent_controller.memory.models import TrajectoryStep
from agent_controller.memory.reflection import ReflectionEngine


def test_reflect_parses_json_and_populates_tags():
    engine = ReflectionEngine(model="test", api_key="x", base_url="")
    engine._complete = lambda prompt, system: '{"reflection": "成功关键是先点击开始", "tags": ["open-app", "calc"], "workaround": ""}'
    reflection, tags, anti = engine.reflect("打开计算器", [TrajectoryStep(tool="click", target="start", outcome="changed")], None)
    assert reflection == "成功关键是先点击开始"
    assert tags == ["open-app", "calc"]
    assert anti is None


def test_reflect_returns_defaults_on_invalid_json():
    engine = ReflectionEngine(model="test", api_key="x", base_url="")
    engine._complete = lambda prompt, system: "not json"
    reflection, tags, anti = engine.reflect("打开计算器", [], None)
    assert reflection == ""
    assert tags == []
    assert anti is None


def test_reflect_detects_failure_from_error():
    engine = ReflectionEngine(model="test", api_key="x", base_url="")
    called = {}
    def _capture(prompt, system):
        called["prompt"] = prompt
        return '{"reflection": "缺少权限", "tags": ["permission"], "workaround": "以管理员运行"}'
    engine._complete = _capture
    reflection, tags, anti = engine.reflect("打开计算器", [], RuntimeError("权限不足"))
    assert "failure" in called["prompt"] or "error" in called["prompt"].lower()
    assert anti is not None
    assert anti.symptom == "权限不足"


def test_reflect_failure_with_invalid_json_returns_no_anti_pattern():
    engine = ReflectionEngine(model="test", api_key="x", base_url="")
    engine._complete = lambda prompt, system: "not json"
    reflection, tags, anti = engine.reflect("打开计算器", [], RuntimeError("权限不足"))
    assert reflection == ""
    assert tags == []
    assert anti is None
