from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class ActionResult:
    answer: str
    confidence: float = 0.0
    rationale: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
