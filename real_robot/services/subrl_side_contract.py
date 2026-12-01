"""Compatibility alias for :mod:`parts_side_contract`.

Use the PARTS module for new integrations. Both names share one module object,
including private globals, so existing imports and patches retain their behavior.
"""
from importlib import import_module as _import_module
import sys as _sys

_implementation = _import_module("parts_side_contract")

_sys.modules[__name__] = _implementation
