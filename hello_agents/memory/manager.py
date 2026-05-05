"""Local MemoryManager compatible with the chapter 8 tutorial API."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
import json

from .base import MemoryConfig, MemoryItem
from .text import rank_items


class MemoryManager:
    """Manage working, episodic and semantic memories with local persistence."""

    def __init__(
        self,
        config: MemoryConfig | None = None,
        user_id: str = "default_user",
        storage_path: str | Path | None = None,
        enable_working: bool = True,
        enable_episodic: bool = True,
        enable_semantic: bool = True,
        enable_perceptual: bool = False,
    ):
        self.config = config or MemoryConfig()
        if storage_path is not None:
            self.config.storage_path = str(storage_path)
        self.user_id = user_id
        self.enabled_types = {
            name
            for name, enabled in {
                "working": enable_working,
                "episodic": enable_episodic,
                "semantic": enable_semantic,
                "perceptual": enable_perceptual,
            }.items()
            if enabled
        }
        self.storage_path = Path(self.config.storage_path)
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> list[MemoryItem]:
        if not self.storage_path.exists():
            return []
        data = json.loads(self.storage_path.read_text(encoding="utf-8"))
        return [MemoryItem.from_dict(item) for item in data]

    def _save(self, memories: list[MemoryItem]) -> None:
        self.storage_path.write_text(
            json.dumps([memory.to_dict() for memory in memories], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def add_memory(
        self,
        content: str,
        memory_type: str = "working",
        importance: float | None = None,
        metadata: dict[str, Any] | None = None,
        auto_classify: bool = False,
    ) -> str:
        if auto_classify:
            memory_type = self._classify_memory_type(content, metadata)
        if memory_type not in self.enabled_types:
            raise ValueError(f"Unsupported memory type: {memory_type}")
        item = MemoryItem.create(
            content=content,
            memory_type=memory_type,
            user_id=self.user_id,
            importance=0.5 if importance is None else importance,
            metadata=metadata,
        )
        memories = self._load()
        memories.append(item)
        memories = self._enforce_capacity(memories)
        self._save(memories)
        return item.id

    def retrieve_memories(
        self,
        query: str,
        memory_types: list[str] | None = None,
        limit: int = 10,
        min_importance: float = 0.0,
        time_range: tuple[str, str] | None = None,
    ) -> list[MemoryItem]:
        target_types = set(memory_types or self.enabled_types)
        candidates = [
            memory
            for memory in self._load()
            if memory.user_id == self.user_id
            and memory.memory_type in target_types
            and memory.importance >= min_importance
            and self._in_time_range(memory, time_range)
        ]
        ranked = rank_items(query, [memory.to_dict() for memory in candidates], limit=limit)
        ranked_ids = {item["id"] for item in ranked}
        if ranked_ids:
            memories = self._load()
            now = datetime.now().isoformat(timespec="seconds")
            for memory in memories:
                if memory.id in ranked_ids:
                    memory.access_count += 1
                    memory.last_accessed_at = now
            self._save(memories)
        return [MemoryItem.from_dict(item) for item in ranked]

    def get_memory(self, memory_id: str) -> MemoryItem | None:
        return next((memory for memory in self._load() if memory.id == memory_id), None)

    def update_memory(
        self,
        memory_id: str,
        content: str | None = None,
        importance: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        memories = self._load()
        updated = False
        for memory in memories:
            if memory.id == memory_id:
                if content is not None:
                    memory.content = content
                if importance is not None:
                    memory.importance = max(0.0, min(1.0, float(importance)))
                if metadata is not None:
                    memory.metadata.update(metadata)
                updated = True
        if updated:
            self._save(memories)
        return updated

    def remove_memory(self, memory_id: str) -> bool:
        memories = self._load()
        kept = [memory for memory in memories if memory.id != memory_id]
        if len(kept) == len(memories):
            return False
        self._save(kept)
        return True

    def forget_memories(
        self,
        strategy: str = "importance_based",
        threshold: float = 0.1,
        max_age_days: int = 30,
    ) -> int:
        memories = self._load()
        now = datetime.now()
        if strategy == "time_based":
            cutoff = now - timedelta(days=max_age_days)
            kept = [
                memory
                for memory in memories
                if datetime.fromisoformat(memory.timestamp) >= cutoff or memory.importance >= threshold
            ]
        elif strategy == "capacity_based":
            ordered = sorted(memories, key=lambda memory: (memory.importance, memory.access_count), reverse=True)
            kept = ordered[: self.config.max_capacity]
        else:
            kept = [memory for memory in memories if memory.importance >= threshold]
        self._save(kept)
        return len(memories) - len(kept)

    def consolidate_memories(
        self,
        from_type: str = "working",
        to_type: str = "episodic",
        importance_threshold: float = 0.7,
    ) -> int:
        if to_type not in self.enabled_types:
            raise ValueError(f"Unsupported target memory type: {to_type}")
        memories = self._load()
        count = 0
        for memory in memories:
            if memory.memory_type == from_type and memory.importance >= importance_threshold:
                memory.memory_type = to_type
                memory.importance = min(1.0, memory.importance * 1.05)
                count += 1
        self._save(memories)
        return count

    def get_memory_stats(self) -> dict[str, Any]:
        memories = [memory for memory in self._load() if memory.user_id == self.user_id]
        by_type: dict[str, dict[str, Any]] = {}
        for memory in memories:
            stats = by_type.setdefault(memory.memory_type, {"count": 0, "avg_importance": 0.0})
            stats["count"] += 1
            stats["avg_importance"] += memory.importance
        for stats in by_type.values():
            if stats["count"]:
                stats["avg_importance"] /= stats["count"]
        return {
            "user_id": self.user_id,
            "enabled_types": sorted(self.enabled_types),
            "total_memories": len(memories),
            "memories_by_type": by_type,
        }

    def clear_all_memories(self) -> None:
        self._save([memory for memory in self._load() if memory.user_id != self.user_id])

    def _classify_memory_type(self, content: str, metadata: dict[str, Any] | None) -> str:
        if metadata and metadata.get("event_type"):
            return "episodic"
        if any(word in content.lower() for word in ("prefer", "rule", "concept", "knowledge")):
            return "semantic"
        return "working"

    def _enforce_capacity(self, memories: list[MemoryItem]) -> list[MemoryItem]:
        working = [memory for memory in memories if memory.memory_type == "working" and memory.user_id == self.user_id]
        if len(working) <= self.config.working_memory_capacity:
            return memories
        keep_working = set(
            memory.id
            for memory in sorted(working, key=lambda memory: (memory.importance, memory.timestamp), reverse=True)[
                : self.config.working_memory_capacity
            ]
        )
        return [
            memory
            for memory in memories
            if memory.memory_type != "working" or memory.user_id != self.user_id or memory.id in keep_working
        ]

    def _in_time_range(self, memory: MemoryItem, time_range: tuple[str, str] | None) -> bool:
        if time_range is None:
            return True
        start, end = time_range
        timestamp = datetime.fromisoformat(memory.timestamp)
        return datetime.fromisoformat(start) <= timestamp <= datetime.fromisoformat(end)
