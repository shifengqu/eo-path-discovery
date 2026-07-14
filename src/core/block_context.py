from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class BlockContext:
    """Metadata describing where an EO equation block comes from.

    The current MVP keeps this as optional context so existing EquationSystem
    builders remain compatible. Future adapters can populate it when extracting
    blocks from full flowsheets, complex units, or imported EO graphs.
    """

    block_type: str = "generic"
    source: str = "synthetic_benchmark"
    index_sets: dict[str, list[Any]] = field(default_factory=dict)
    physical_features: dict[str, bool] = field(default_factory=dict)
    source_info: dict[str, Any] = field(default_factory=dict)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "block_context": {
                "block_type": self.block_type,
                "source": self.source,
                "index_sets": dict(self.index_sets),
                "physical_features": dict(self.physical_features),
                "source_info": dict(self.source_info),
            }
        }
