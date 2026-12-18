"""Deterministic high-value motion evidence selection."""

from .features import CandidateWindow, SelectionConfig, compute_candidates, generate_window_starts
from .selector import deterministic_random_baseline, select_segments, summarize_set

__all__ = [
    "CandidateWindow",
    "SelectionConfig",
    "compute_candidates",
    "deterministic_random_baseline",
    "generate_window_starts",
    "select_segments",
    "summarize_set",
]
