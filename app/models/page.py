from dataclasses import dataclass, field
from typing import Dict, List

from app.models.block import Block


@dataclass
class Page:

    page_number: int

    text: str

    page_type: str = "unknown"

    metadata: Dict = field(default_factory=dict)

    blocks: List[Block] = field(default_factory=list)