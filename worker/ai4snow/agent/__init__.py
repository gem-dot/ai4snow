"""Local-only AI4Snow Agent add-on.

This package deliberately keeps the existing CV pipeline untouched.  The
agent may submit that pipeline through a fixed, audited adapter, but it never
offers arbitrary shell or filesystem tools to a model.
"""

__version__ = "0.2.0"
