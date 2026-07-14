from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class Equation:
    name: str
    kind: str
    variables: list[str]
    residual_func: Callable[[dict[str, float]], float]
    metadata: dict[str, Any] = field(default_factory=dict)

    def residual(self, values: dict[str, float]) -> float:
        return float(self.residual_func(values))

