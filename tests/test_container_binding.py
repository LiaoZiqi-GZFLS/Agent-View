"""Tests for container-child binding (``bind_children_to_marked``).

A child element should attach to the *innermost* enclosing container by setting
``element.parent_id`` to that container's registry ID. Binding triggers either
when the child's bbox is fully inside the container or when their IoU >= 0.5.
"""

from agent_controller.perception.containers import bind_children_to_marked
from agent_controller.perception.detector import UIElement
from agent_controller.representation.registry import MarkedElement


def _marked(element_id: str, type_: str, bbox):
    return MarkedElement(element_id, UIElement(type=type_, bbox=bbox, confidence=1.0))


def test_child_binds_to_innermost_container():
    # Outer container fully contains inner container; both contain the child.
    outer = _marked("el_1", "container", (0, 0, 200, 200))
    inner = _marked("el_2", "container", (10, 10, 100, 100))
    child = _marked("btn_1", "button", (20, 20, 30, 30))
    marked = [outer, inner, child]

    result = bind_children_to_marked(marked)

    # Child should attach to the smallest enclosing container (inner).
    assert child.element.parent_id == "el_2"
    # Containers themselves are not given a parent here.
    assert outer.element.parent_id is None
    assert inner.element.parent_id is None
    # The function returns the same list for convenience.
    assert result is marked


def test_iou_binding_triggers_when_not_fully_inside():
    # The child is larger than the container and not fully inside, but their
    # overlap is >= 0.5 IoU, so binding should still occur.
    container = _marked("el_1", "container", (0, 0, 100, 100))
    child = _marked("btn_1", "button", (0, 0, 110, 110))

    bind_children_to_marked([container, child])

    assert child.element.parent_id == "el_1"


def test_no_container_means_no_parent_id():
    a = _marked("btn_1", "button", (0, 0, 30, 30))
    b = _marked("input_1", "input", (50, 50, 30, 30))

    bind_children_to_marked([a, b])

    assert a.element.parent_id is None
    assert b.element.parent_id is None


def test_overlapping_but_not_containing_does_not_bind():
    # Container and child overlap only slightly (IoU < 0.5) and the child is
    # not fully inside the container, so no binding should occur.
    container = _marked("el_1", "container", (0, 0, 100, 100))
    child = _marked("btn_1", "button", (90, 90, 100, 100))

    bind_children_to_marked([container, child])

    assert child.element.parent_id is None
