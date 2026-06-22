from agent_controller.recovery.models import Checkpoint
from agent_controller.recovery.stack import (
    CheckpointStack,
    get_current_stack,
    set_current_stack,
    clear_current_stack,
)


def _cp(label):
    return Checkpoint(label=label, markup="m", step_index=0, created_at="2026-06-22T10:00:00")


def test_push_peek():
    s = CheckpointStack()
    assert s.peek() is None
    s.push(_cp("a"))
    s.push(_cp("b"))
    assert s.peek().label == "b"


def test_find_by_label_returns_nearest_match():
    s = CheckpointStack()
    s.push(_cp("a"))
    s.push(_cp("b"))
    s.push(_cp("a"))
    assert s.find("a").label == "a"
    assert s.find("missing") is None


def test_note_outcome_counts_actions():
    s = CheckpointStack()
    s.note_outcome("changed")
    s.note_outcome("unchanged")
    assert s.actions_seen == 2


def test_note_outcome_changed_resets_streak():
    s = CheckpointStack(stuck_threshold=2)
    s.note_outcome("unchanged")
    assert s.consecutive_unchanged == 1
    s.note_outcome("changed")
    assert s.consecutive_unchanged == 0


def test_note_outcome_unverified_neither_counts_nor_resets_streak():
    s = CheckpointStack(stuck_threshold=2)
    s.note_outcome("unchanged")
    s.note_outcome("unverified")
    assert s.consecutive_unchanged == 1


def test_note_outcome_returns_suggestion_at_threshold():
    s = CheckpointStack(stuck_threshold=2)
    s.push(_cp("阶段A"))
    assert s.note_outcome("unchanged") is None
    suggestion = s.note_outcome("unchanged")
    assert suggestion is not None
    assert "阶段A" in suggestion
    assert "restore" in suggestion


def test_note_outcome_suggestion_without_checkpoint_uses_bare_restore():
    s = CheckpointStack(stuck_threshold=1)
    suggestion = s.note_outcome("unchanged")
    assert "restore()" in suggestion


def test_contextvar_set_get_clear():
    assert get_current_stack() is None
    s = CheckpointStack()
    set_current_stack(s)
    assert get_current_stack() is s
    clear_current_stack()
    assert get_current_stack() is None


def test_current_stack_visible_across_threads():
    """The session stack must be visible from a worker thread.

    smolagents executes tool calls in a separate worker thread, so a
    ContextVar (thread/context-isolated) would read None there and silently
    disable recovery. The session holder must be plain process-global state so
    a stack set on the main thread is visible wherever a tool runs.
    """
    import threading

    set_current_stack(CheckpointStack())
    seen = {}
    try:
        t = threading.Thread(target=lambda: seen.update(stack=get_current_stack()))
        t.start()
        t.join()
        assert seen["stack"] is not None
    finally:
        clear_current_stack()
