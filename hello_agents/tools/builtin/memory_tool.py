"""MemoryTool for Agent memory operations."""

from __future__ import annotations

from typing import Any

from ...memory import MemoryConfig, MemoryManager
from ..base import Tool, ToolParameter
from ..response import ToolResponse


class MemoryTool(Tool):
    """Store, retrieve, summarize and manage memories."""

    def __init__(
        self,
        user_id: str = "default_user",
        memory_config: MemoryConfig | None = None,
        memory_types: list[str] | None = None,
        storage_path: str | None = None,
    ):
        super().__init__(
            name="memory",
            description="Memory tool for storing and retrieving conversation history, knowledge and experiences.",
        )
        self.memory_types = memory_types or ["working", "episodic", "semantic"]
        self.memory_manager = MemoryManager(
            config=memory_config,
            user_id=user_id,
            storage_path=storage_path,
            enable_working="working" in self.memory_types,
            enable_episodic="episodic" in self.memory_types,
            enable_semantic="semantic" in self.memory_types,
            enable_perceptual="perceptual" in self.memory_types,
        )

    def run(self, parameters: dict[str, Any]) -> ToolResponse:
        action = parameters.get("action")
        kwargs = {key: value for key, value in parameters.items() if key != "action"}
        result = self.execute(action, **kwargs)
        return ToolResponse.success(text=str(result), data=result if isinstance(result, dict) else {"output": result})

    def get_parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(name="action", type="string", description="add/search/summary/stats/update/remove/forget/consolidate/clear_all", required=True),
            ToolParameter(name="content", type="string", description="Memory content", required=False),
            ToolParameter(name="query", type="string", description="Search query", required=False),
            ToolParameter(name="memory_type", type="string", description="working/episodic/semantic/perceptual", required=False),
            ToolParameter(name="importance", type="number", description="Importance from 0.0 to 1.0", required=False),
            ToolParameter(name="limit", type="integer", description="Result limit", required=False),
        ]

    def execute(self, action: str, **kwargs: Any) -> dict[str, Any]:
        if action == "add":
            memory_id = self.memory_manager.add_memory(
                content=kwargs.get("content", ""),
                memory_type=kwargs.get("memory_type", "working"),
                importance=kwargs.get("importance", 0.5),
                metadata={key: value for key, value in kwargs.items() if key not in {"content", "memory_type", "importance"}},
                auto_classify=False,
            )
            return {"ok": True, "memory_id": memory_id}
        if action == "search":
            results = self.memory_manager.retrieve_memories(
                query=kwargs.get("query", ""),
                memory_types=[kwargs["memory_type"]] if kwargs.get("memory_type") else kwargs.get("memory_types"),
                limit=int(kwargs.get("limit", 5)),
                min_importance=float(kwargs.get("min_importance", 0.0)),
            )
            return {"ok": True, "results": [memory.to_dict() for memory in results]}
        if action == "summary":
            return {"ok": True, "summary": self.memory_manager.get_memory_stats()}
        if action == "stats":
            return {"ok": True, "stats": self.memory_manager.get_memory_stats()}
        if action == "update":
            updated = self.memory_manager.update_memory(
                kwargs.get("memory_id", ""),
                content=kwargs.get("content"),
                importance=kwargs.get("importance"),
                metadata=kwargs.get("metadata"),
            )
            return {"ok": updated}
        if action == "remove":
            return {"ok": self.memory_manager.remove_memory(kwargs.get("memory_id", ""))}
        if action == "forget":
            removed = self.memory_manager.forget_memories(
                strategy=kwargs.get("strategy", "importance_based"),
                threshold=float(kwargs.get("threshold", 0.1)),
                max_age_days=int(kwargs.get("max_age_days", 30)),
            )
            return {"ok": True, "removed": removed}
        if action == "consolidate":
            count = self.memory_manager.consolidate_memories(
                from_type=kwargs.get("from_type", "working"),
                to_type=kwargs.get("to_type", "episodic"),
                importance_threshold=float(kwargs.get("importance_threshold", 0.7)),
            )
            return {"ok": True, "consolidated": count}
        if action == "clear_all":
            self.memory_manager.clear_all_memories()
            return {"ok": True}
        return {"ok": False, "error": f"Unsupported memory action: {action}"}
