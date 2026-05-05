"""Lightweight memory primitives for HelloAgents.

The tutorial version can use external vector and graph stores.  The default
implementation here is intentionally local and dependency-light so the framework
has a working Memory/RAG baseline out of the box.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any
import uuid


@dataclass
class MemoryItem:
    """A single memory entry."""

    id: str
    content: str
    memory_type: str
    user_id: str
    timestamp: str
    importance: float = 0.5
    metadata: dict[str, Any] = field(default_factory=dict)
    access_count: int = 0
    last_accessed_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def create(
        cls,
        content: str,
        memory_type: str,
        user_id: str,
        importance: float = 0.5,
        metadata: dict[str, Any] | None = None,
    ) -> "MemoryItem":
        return cls(
            id=str(uuid.uuid4()),
            content=content,
            memory_type=memory_type,
            user_id=user_id,
            timestamp=datetime.now().isoformat(timespec="seconds"),
            importance=max(0.0, min(1.0, float(importance))),
            metadata=metadata or {},
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryItem":
        return cls(
            id=str(data["id"]),
            content=str(data.get("content", "")),
            memory_type=str(data.get("memory_type", "working")),
            user_id=str(data.get("user_id", "default_user")),
            timestamp=str(data.get("timestamp", datetime.now().isoformat(timespec="seconds"))),
            importance=float(data.get("importance", 0.5)),
            metadata=dict(data.get("metadata", {})),
            access_count=int(data.get("access_count", 0)),
            last_accessed_at=data.get("last_accessed_at"),
        )


@dataclass
class MemoryConfig:
    """Configuration for the local memory system."""

    storage_path: str = "./memory_data/memory.json"
    max_capacity: int = 1000
    working_memory_capacity: int = 50
    importance_threshold: float = 0.1
