"""Compatibility alias for :mod:`parts_offline_buffer`.

Use the PARTS module for new integrations. Both names share one module object,
including private globals, so existing imports and patches retain their behavior.
"""
from importlib import import_module as _import_module
import sys as _sys

_implementation = _import_module("parts_offline_buffer")

if __name__ == "__main__":
    _implementation.main()
else:
    _sys.modules[__name__] = _implementation
