"""Outline data contracts (`Outline`, `OutlineSection`, `SectionRole`, `AssignedTable`).

Re-exports the canonical Pydantic models defined in `app.schemas.pipeline` so callers
importing from either `app.schemas.outline` or `app.schemas.pipeline` share identical types.
"""

from app.schemas.pipeline import (
    AssignedTable,
    Outline,
    OutlineSection,
    SectionRole,
)

__all__ = [
    "AssignedTable",
    "Outline",
    "OutlineSection",
    "SectionRole",
]
