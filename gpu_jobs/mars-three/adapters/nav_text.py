"""The fixed navigation strings (Sudesh, 16 Dec 2026 00:31 IST: "navigation text is fine"), shared by the Alpamayo adapters.

The text comes ONLY from the turn-level command (left, straight, right, unknown one-hot), one fixed string per command.
It never carries a distance or anything read from the route, the centreline or the scene, and it is constant while the
command is unchanged. The phrasing and casing follow the README / model-card example "Turn right in 30m" with the
distance removed ("Turn right"); "Go straight" has no example in either README, so it is Sudesh's own string.
"""

from __future__ import annotations

#: command index (NAVSIM one-hot order left, straight, right, unknown) -> the exact string sent to the model
NAV_TEXT_BY_COMMAND = ("Turn left", "Go straight", "Turn right", "Go straight")  # unknown is sent as straight and logged


def nav_text_for(command) -> tuple[str, int]:
    """(exact string, command index). The index is argmax of the one-hot; an all-zero command is index 3 (unknown)."""
    values = [float(v) for v in command]
    if len(values) != 4:
        raise ValueError(f"command must be the 4-way NAVSIM one-hot, got {values}")
    idx = max(range(4), key=lambda i: values[i]) if any(v > 0.5 for v in values) else 3
    return NAV_TEXT_BY_COMMAND[idx], idx
