"""Hierarchical planning (Agent-S Manager/Worker), Phase 1.

A gated, best-effort orchestration layer that decomposes a task into ordered
subtasks, executes each by reusing the existing CodeAgent as a Worker, and
replans the remaining subtasks after each one. Off (planning_enabled=False)
restores today's flat agent.run loop byte-for-byte.
"""

from agent_controller.planning.models import Plan, Subtask, SubtaskOutcome

__all__ = ["Plan", "Subtask", "SubtaskOutcome"]
