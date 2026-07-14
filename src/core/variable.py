from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Variable:
    name: str
    kind: str
    index: int | tuple[int, ...] | None = None
    bounds: tuple[float | None, float | None] = (None, None)
    scale: float = 1.0
    initial_value: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

