"""Local RAG pipeline compatible with the chapter 8 tutorial API."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import json
import uuid

from ..text import rank_items, tokenize
from .document import chunk_markdown, load_text_document


class RAGPipeline:
    """Index text chunks and retrieve them with local lexical ranking."""

    def __init__(self, storage_path: str | Path = "./memory_data/rag.json", namespace: str = "default"):
        self.storage_path = Path(storage_path)
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        self.namespace = namespace

    def _load(self) -> list[dict[str, Any]]:
        if not self.storage_path.exists():
            return []
        return json.loads(self.storage_path.read_text(encoding="utf-8"))

    def _save(self, chunks: list[dict[str, Any]]) -> None:
        self.storage_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")

    def add_text(
        self,
        text: str,
        document_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        chunk_size: int = 800,
        chunk_overlap: int = 100,
    ) -> int:
        metadata = metadata or {}
        document_id = document_id or str(uuid.uuid4())
        chunks = self._load()
        for index, chunk in enumerate(chunk_markdown(text, chunk_size, chunk_overlap)):
            content = chunk["content"]
            chunks.append(
                {
                    "id": str(uuid.uuid4()),
                    "document_id": document_id,
                    "namespace": self.namespace,
                    "chunk_index": index,
                    "heading": chunk.get("heading"),
                    "content": content,
                    "source": metadata.get("source", document_id),
                    "metadata": metadata,
                    "tokens": tokenize(content),
                }
            )
        self._save(chunks)
        return len([chunk for chunk in chunks if chunk["document_id"] == document_id and chunk["namespace"] == self.namespace])

    def add_document(
        self,
        file_path: str | Path,
        document_id: str | None = None,
        chunk_size: int = 800,
        chunk_overlap: int = 100,
    ) -> int:
        path = Path(file_path)
        return self.add_text(
            load_text_document(path),
            document_id=document_id or path.stem,
            metadata={"source": str(path)},
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def search(self, query: str, limit: int = 5, min_score: float = 0.0) -> list[dict[str, Any]]:
        candidates = [chunk for chunk in self._load() if chunk.get("namespace") == self.namespace]
        results = rank_items(query, candidates, limit=limit)
        return [result for result in results if float(result.get("score", 0.0)) >= min_score]

    def ask(self, question: str, limit: int = 5) -> dict[str, Any]:
        sources = self.search(question, limit=limit)
        if not sources:
            return {
                "answer": "No relevant knowledge was found in the local RAG index.",
                "sources": [],
            }
        context = "\n".join(source["content"] for source in sources)
        return {
            "answer": f"Based on the retrieved knowledge:\n{context}",
            "sources": sources,
        }

    def stats(self) -> dict[str, Any]:
        chunks = [chunk for chunk in self._load() if chunk.get("namespace") == self.namespace]
        return {
            "namespace": self.namespace,
            "chunks": len(chunks),
            "documents": len({chunk["document_id"] for chunk in chunks}),
        }

    def clear(self) -> int:
        chunks = self._load()
        kept = [chunk for chunk in chunks if chunk.get("namespace") != self.namespace]
        removed = len(chunks) - len(kept)
        self._save(kept)
        return removed


def create_rag_pipeline(**kwargs: Any) -> RAGPipeline:
    storage_path = kwargs.get("storage_path") or "./memory_data/rag.json"
    namespace = kwargs.get("rag_namespace") or kwargs.get("namespace") or "default"
    return RAGPipeline(storage_path=storage_path, namespace=namespace)
