"""Public API for Foundation-backed 2D human annotation."""

from .api import HumanAnnotationResult, annotate_video

__all__ = ['annotate_video', 'HumanAnnotationResult']
