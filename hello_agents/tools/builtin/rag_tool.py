"""RAGTool for retrieval-augmented question answering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ...memory.rag import RAGPipeline
from ..base import Tool, ToolParameter
from ..response import ToolResponse


class RAGTool(Tool):
    """Local RAG tool with tutorial-compatible actions."""

    def __init__(
        self,
        knowledge_base_path: str = "./knowledge_base",
        collection_name: str = "rag_knowledge_base",
        rag_namespace: str = "default",
        storage_path: str | None = None,
        **_: Any,
    ):
        super().__init__(
            name="rag",
            description="RAG tool for indexing documents, searching knowledge and answering with citations.",
        )
        self.knowledge_base_path = Path(knowledge_base_path)
        self.knowledge_base_path.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.rag_namespace = rag_namespace
        self.pipeline = RAGPipeline(
            storage_path=storage_path or self.knowledge_base_path / "rag_index.json",
            namespace=rag_namespace,
        )

    def run(self, parameters: dict[str, Any]) -> ToolResponse:
        action = parameters.get("action")
        kwargs = {key: value for key, value in parameters.items() if key != "action"}
        result = self.execute(action, **kwargs)
        return ToolResponse.success(text=str(result), data=result if isinstance(result, dict) else {"output": result})

    def get_parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(name="action", type="string", description="add_text/add_document/search/ask/stats/clear", required=True),
            ToolParameter(name="text", type="string", description="Text to index", required=False),
            ToolParameter(name="file_path", type="string", description="Document path to index", required=False),
            ToolParameter(name="query", type="string", description="Search query", required=False),
            ToolParameter(name="question", type="string", description="Question for RAG answer", required=False),
            ToolParameter(name="limit", type="integer", description="Result limit", required=False),
        ]

    def execute(self, action: str, **kwargs: Any) -> dict[str, Any]:
        if action == "add_text":
            count = self.pipeline.add_text(
                text=kwargs.get("text", ""),
                document_id=kwargs.get("document_id"),
                metadata={key: value for key, value in kwargs.items() if key not in {"text", "document_id"}},
                chunk_size=int(kwargs.get("chunk_size", 800)),
                chunk_overlap=int(kwargs.get("chunk_overlap", 100)),
            )
            return {"ok": True, "chunks_added": count}
        if action == "add_document":
            count = self.pipeline.add_document(
                file_path=kwargs.get("file_path", ""),
                document_id=kwargs.get("document_id"),
                chunk_size=int(kwargs.get("chunk_size", 800)),
                chunk_overlap=int(kwargs.get("chunk_overlap", 100)),
            )
            return {"ok": True, "chunks_added": count}
        if action == "search":
            return {
                "ok": True,
                "results": self.pipeline.search(
                    query=kwargs.get("query") or kwargs.get("question", ""),
                    limit=int(kwargs.get("limit", 5)),
                    min_score=float(kwargs.get("min_score", 0.0)),
                ),
            }
        if action == "ask":
            result = self.pipeline.ask(
                question=kwargs.get("question") or kwargs.get("query", ""),
                limit=int(kwargs.get("limit", 5)),
            )
            return {"ok": True, **result}
        if action == "stats":
            return {"ok": True, "stats": self.pipeline.stats()}
        if action == "clear":
            return {"ok": True, "removed": self.pipeline.clear()}
        return {"ok": False, "error": f"Unsupported RAG action: {action}"}
