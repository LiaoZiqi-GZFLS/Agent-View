"""Data model for an in-session recovery checkpoint (safe point).

A Checkpoint captures the screen state at a stable stage of a task. It is
held only in memory for the duration of one task run — never persisted —
because a safe point only makes sense for re-doing a stage of the *current*
task; next task's screen has moved on.
"""
from dataclasses import dataclass


@dataclass
class Checkpoint:
    label: str          # name the LLM gave this safe point, e.g. "已打开计算器"
    markup: str         # screen element markup at checkpoint time (perceive_screen text)
    step_index: int     # actions seen so far when this checkpoint was taken
    created_at: str      # ISO 8601 timestamp
