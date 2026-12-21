"""Public Tool Registry module.

The implementation lives with the Harness so authorization, validation and
execution cannot drift apart.  This module preserves the explicit adapter
boundary expected by callers.
"""
from .harness import ToolRegistry, ToolSpec

__all__ = ["ToolRegistry", "ToolSpec"]
