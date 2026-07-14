from __future__ import annotations

from typing import Any

from .equation_system import EquationSystem


# Compatibility alias: the existing EquationSystem data structure already
# represents a square EO equation block in the current MVP. New code should use
# EquationBlock when it wants to emphasize block-level scope, while old imports
# can continue to use EquationSystem unchanged.
EquationBlock = EquationSystem


def extract_blocks_from_flowsheet(model: Any) -> list[EquationBlock]:
    """Extract strongly coupled EO blocks from a full flowsheet model.

    Placeholder for future adapters. A production implementation may use DOF
    analysis, Dulmage-Mendelsohn decomposition, BLT decomposition, SCC analysis,
    and simulator-specific model introspection.
    """

    raise NotImplementedError("Full-flowsheet block extraction is outside the current MVP scope.")
