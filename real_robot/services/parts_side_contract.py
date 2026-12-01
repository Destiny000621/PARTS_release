"""Physical-arm and visual-feature identity shared by PARTS services."""

from __future__ import annotations

import json
from numbers import Integral
from pathlib import Path


def parse_control_side(value):
    if value is None:
        return None
    if not isinstance(value, str) or value not in ("left", "right"):
        raise ValueError("control_side must be 'left', 'right', or unset")
    return value


def require_control_side(expected, actual, source="request"):
    """Unset legacy identities match one another, never an explicit arm."""
    expected = parse_control_side(expected)
    actual = parse_control_side(actual)
    if actual != expected:
        raise ValueError(f"{source} control_side mismatch: expected {expected!r}, got {actual!r}")


def parse_visual_feature(value):
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("visual_feature must be a nonempty string or unset")
    return value


def require_visual_feature(expected, actual, source="request"):
    expected = parse_visual_feature(expected)
    actual = parse_visual_feature(actual)
    if actual != expected:
        raise ValueError(f"{source} visual_feature mismatch: expected {expected!r}, got {actual!r}")


def parse_execute_steps(value, chunk_len=None):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError("execute_steps must be a positive integer or unset")
    if chunk_len is not None and value > chunk_len:
        raise ValueError("execute_steps cannot exceed chunk_len")
    return int(value)


def require_execute_steps(expected, actual, source="request"):
    expected, actual = parse_execute_steps(expected), parse_execute_steps(actual)
    if actual != expected:
        raise ValueError(f"{source} execute_steps mismatch: expected {expected!r}, got {actual!r}")


def parse_wire_action_mask(value):
    """Optional action identity, separate from the network's fixed tensor shape."""
    if value is None:
        return None
    if isinstance(value, str):
        value = value.split(",")
    try:
        mask = tuple(float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ValueError("action_mask must be a sequence of binary values") from exc
    if not mask or not any(mask) or any(v not in (0., 1.) for v in mask):
        raise ValueError("action_mask must contain binary values and an active coordinate")
    return mask


def require_wire_action_mask(expected, actual, source="request", *, required=False):
    expected, actual = parse_wire_action_mask(expected), parse_wire_action_mask(actual)
    if actual is None and not required:
        return  # preserve existing clients that predate explicit mask transport
    if expected is None or actual != expected:
        raise ValueError(f"{source} action_mask mismatch: expected {expected}, got {actual}")


def parse_valid_steps(value, chunk_len, *, required=False, done=None):
    """Executed prefix length. Only terminal windows may be shorter than C."""
    if value is None:
        if required:
            raise ValueError("explicit execute_steps transitions require valid_steps")
        return int(chunk_len)
    if getattr(value, "ndim", None) == 0 and hasattr(value, "item"):
        value = value.item()  # scalar NumPy journal value; never truncate a float
    if isinstance(value, bool) or not isinstance(value, Integral) or not 1 <= value <= chunk_len:
        raise ValueError(f"valid_steps must be an integer in [1, {chunk_len}]")
    if done is not None and value < chunk_len and not bool(done):
        raise ValueError("short valid_steps requires a terminal transition")
    return int(value)


def validate_journal_control_side(journal, side, visual_feature=None, execute_steps=None):
    """Read the sidecar before opening/restoring replay; never label existing data."""
    side = parse_control_side(side)
    visual_feature = parse_visual_feature(visual_feature)
    execute_steps = parse_execute_steps(execute_steps)
    journal = Path(journal).expanduser()
    path = journal.with_name(journal.name + ".contract.json")
    if not path.exists():
        if side is None and visual_feature is None and execute_steps is None:
            return None
        raise RuntimeError(f"Explicit-side replay requires {path}; start its matching learner "
                           "to establish a fresh journal contract first")
    try:
        contract = json.loads(path.read_text())
        if contract["schema_version"] != 1:
            raise ValueError("unsupported replay schema_version")
        require_control_side(side, contract.get("control_side"), "replay contract")
        require_visual_feature(visual_feature, contract.get("visual_feature"), "replay contract")
        require_execute_steps(execute_steps, contract.get("execute_steps"), "replay contract")
        if execute_steps is not None:
            parse_execute_steps(execute_steps, contract["chunk_len"])
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise RuntimeError(f"Invalid replay side identity {path}: {exc}") from exc
    return contract
