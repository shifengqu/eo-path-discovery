from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class BlockInfo:
    block_id: int
    variables: list[str]
    size: int
    equations: list[str] = field(default_factory=list)
    kind: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SolutionPath:
    T: list[str]
    R: list[str]
    M: dict[str, str]
    B: list[BlockInfo]
    execution: dict[str, Any] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def I(self) -> dict[str, Any]:
        """Backward-compatible alias for post-selection execution metadata."""
        return self.execution

    def outer_dim(self) -> int:
        return len(self.T)

    def max_inner_block_size(self) -> int:
        return max((block.size for block in self.B), default=0)

    def path_class(self) -> str:
        return str(self.diagnostics.get("path_class", self._class_from_blocks()))

    def _class_from_blocks(self) -> str:
        max_size = self.max_inner_block_size()
        if max_size <= 1:
            return "A"
        if max_size <= 5:
            return "B"
        if max_size <= 10:
            return "C"
        return "D"

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "T": list(self.T),
            "R": list(self.R),
            "M": dict(self.M),
            "B": [block.to_dict() for block in self.B],
            "execution": dict(self.execution),
            "scores": dict(self.scores),
            "diagnostics": dict(self.diagnostics),
        }

    def to_dict(self) -> dict[str, Any]:
        record = self.to_json_dict()
        record.update(
            {
                "outer_dim": self.outer_dim(),
                "max_inner_block_size": self.max_inner_block_size(),
                "path_class": self.path_class(),
            }
        )
        return record
