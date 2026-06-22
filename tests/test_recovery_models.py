from agent_controller.recovery.models import Checkpoint


def test_checkpoint_fields():
    cp = Checkpoint(
        label="已打开计算器",
        markup="[btn_1] button at (1,2,3,4)",
        step_index=3,
        created_at="2026-06-22T10:00:00",
    )
    assert cp.label == "已打开计算器"
    assert cp.markup == "[btn_1] button at (1,2,3,4)"
    assert cp.step_index == 3
    assert cp.created_at == "2026-06-22T10:00:00"
