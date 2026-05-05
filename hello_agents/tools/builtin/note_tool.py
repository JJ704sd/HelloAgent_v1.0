"""Structured Markdown note tool for long-running agent tasks."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional
from uuid import uuid4

from ..base import Tool, ToolParameter
from ..response import ToolResponse


class NoteTool(Tool):
    """Persist structured notes as Markdown files with front matter."""

    def __init__(self, workspace: str = "./notes"):
        super().__init__(
            name="note",
            description="Structured note tool for task state, conclusions, blockers, actions and references.",
        )
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.index_path = self.workspace / "notes_index.json"
        self.index: Dict[str, Dict[str, Any]] = self._load_index()

    def run(self, parameters: Dict[str, Any]) -> ToolResponse:
        action = parameters.get("action")
        kwargs = {key: value for key, value in parameters.items() if key != "action"}
        result = self.execute(action, **kwargs)
        return ToolResponse.success(text=str(result), data=result if isinstance(result, dict) else {"output": result})

    def get_parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(name="action", type="string", description="create/read/update/search/list/summary/delete", required=True),
            ToolParameter(name="title", type="string", description="Note title", required=False),
            ToolParameter(name="content", type="string", description="Markdown note content", required=False),
            ToolParameter(name="note_id", type="string", description="Note id", required=False),
            ToolParameter(name="note_type", type="string", description="task_state/conclusion/blocker/action/reference/general", required=False),
            ToolParameter(name="tags", type="array", description="Tags", required=False),
            ToolParameter(name="query", type="string", description="Search query", required=False),
            ToolParameter(name="limit", type="integer", description="Result limit", required=False),
        ]

    def execute(self, action: str, **kwargs: Any) -> Dict[str, Any]:
        if action == "create":
            return self._create_note(
                title=kwargs.get("title", "Untitled"),
                content=kwargs.get("content", ""),
                note_type=kwargs.get("note_type", "general"),
                tags=kwargs.get("tags") or [],
            )
        if action == "read":
            return self._read_note(kwargs.get("note_id", ""))
        if action == "update":
            return self._update_note(
                note_id=kwargs.get("note_id", ""),
                title=kwargs.get("title"),
                content=kwargs.get("content"),
                note_type=kwargs.get("note_type"),
                tags=kwargs.get("tags"),
            )
        if action == "search":
            return {
                "ok": True,
                "results": self._search_notes(
                    query=kwargs.get("query", ""),
                    limit=int(kwargs.get("limit", 10)),
                    note_type=kwargs.get("note_type"),
                    tags=kwargs.get("tags"),
                ),
            }
        if action == "list":
            return {
                "ok": True,
                "results": self._list_notes(
                    note_type=kwargs.get("note_type"),
                    tags=kwargs.get("tags"),
                    limit=int(kwargs.get("limit", 20)),
                ),
            }
        if action == "summary":
            return self._summary()
        if action == "delete":
            return self._delete_note(kwargs.get("note_id", ""))
        return {"ok": False, "error": f"Unsupported note action: {action}"}

    def _create_note(self, title: str, content: str, note_type: str, tags: List[str]) -> Dict[str, Any]:
        now = datetime.now().isoformat()
        note_id = f"note_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}"
        metadata = {
            "id": note_id,
            "title": title,
            "type": note_type,
            "tags": list(tags),
            "created_at": now,
            "updated_at": now,
            "file_path": str(self.workspace / f"{note_id}.md"),
        }
        self._write_note(metadata, content)
        self.index[note_id] = metadata
        self._save_index()
        return {"ok": True, "note_id": note_id, "file_path": metadata["file_path"]}

    def _read_note(self, note_id: str) -> Dict[str, Any]:
        metadata = self._metadata_for(note_id)
        path = Path(metadata["file_path"])
        raw = path.read_text(encoding="utf-8")
        parsed_metadata, content = self._parse_markdown(raw)
        parsed_metadata.setdefault("file_path", str(path))
        return {"ok": True, "metadata": parsed_metadata, "content": content}

    def _update_note(
        self,
        note_id: str,
        title: Optional[str] = None,
        content: Optional[str] = None,
        note_type: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        current = self._read_note(note_id)
        metadata = current["metadata"]
        if title is not None:
            metadata["title"] = title
        if note_type is not None:
            metadata["type"] = note_type
        if tags is not None:
            metadata["tags"] = list(tags)
        metadata["updated_at"] = datetime.now().isoformat()
        body = current["content"] if content is None else content
        self._write_note(metadata, body)
        self.index[note_id] = metadata
        self._save_index()
        return {"ok": True, "note_id": note_id}

    def _search_notes(
        self,
        query: str,
        limit: int = 10,
        note_type: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        query_terms = _terms(query)
        results: List[Dict[str, Any]] = []
        for metadata in self._list_notes(note_type=note_type, tags=tags, limit=10_000):
            try:
                note = self._read_note(metadata["id"])
            except Exception:
                continue
            haystack = f"{metadata.get('title', '')} {note['content']}"
            score = _score(query_terms, haystack)
            if query and score <= 0:
                continue
            item = {
                "note_id": metadata["id"],
                "id": metadata["id"],
                "title": metadata.get("title", ""),
                "type": metadata.get("type", "general"),
                "tags": metadata.get("tags", []),
                "content": note["content"],
                "updated_at": metadata.get("updated_at"),
                "score": score,
            }
            results.append(item)
        results.sort(key=lambda item: (item["score"], item.get("updated_at") or ""), reverse=True)
        return results[:limit]

    def _list_notes(
        self,
        note_type: Optional[str] = None,
        tags: Optional[List[str]] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        wanted_tags = set(tags or [])
        results = []
        for metadata in self.index.values():
            if note_type and metadata.get("type") != note_type:
                continue
            if wanted_tags and not wanted_tags.intersection(set(metadata.get("tags", []))):
                continue
            results.append(dict(metadata))
        results.sort(key=lambda item: item.get("updated_at", ""), reverse=True)
        return results[:limit]

    def _summary(self) -> Dict[str, Any]:
        type_distribution: Dict[str, int] = {}
        for metadata in self.index.values():
            note_type = metadata.get("type", "general")
            type_distribution[note_type] = type_distribution.get(note_type, 0) + 1
        recent = self._list_notes(limit=5)
        return {
            "ok": True,
            "total_notes": len(self.index),
            "type_distribution": type_distribution,
            "recent_notes": [
                {
                    "id": item["id"],
                    "title": item.get("title", ""),
                    "type": item.get("type", "general"),
                    "updated_at": item.get("updated_at"),
                }
                for item in recent
            ],
        }

    def _delete_note(self, note_id: str) -> Dict[str, Any]:
        metadata = self._metadata_for(note_id)
        path = Path(metadata["file_path"])
        file_deleted = True
        if path.exists():
            try:
                path.unlink()
            except PermissionError:
                file_deleted = False
                path.write_text(
                    f"---\nid: {note_id}\ndeleted: true\n---\n\nThis note was removed from the active index.",
                    encoding="utf-8",
                )
        del self.index[note_id]
        self._save_index()
        return {"ok": True, "note_id": note_id, "file_deleted": file_deleted}

    def _metadata_for(self, note_id: str) -> Dict[str, Any]:
        if note_id not in self.index:
            raise ValueError(f"Note does not exist: {note_id}")
        return dict(self.index[note_id])

    def _write_note(self, metadata: Dict[str, Any], content: str) -> None:
        path = Path(metadata["file_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self._build_markdown(metadata, content), encoding="utf-8")

    def _build_markdown(self, metadata: Dict[str, Any], content: str) -> str:
        lines = ["---"]
        for key in ["id", "title", "type", "tags", "created_at", "updated_at", "file_path"]:
            value = metadata.get(key)
            if isinstance(value, list):
                rendered = "[" + ", ".join(str(item) for item in value) + "]"
            else:
                rendered = str(value or "")
            lines.append(f"{key}: {rendered}")
        lines.append("---")
        lines.append("")
        lines.append(content)
        return "\n".join(lines)

    def _parse_markdown(self, raw: str) -> tuple[Dict[str, Any], str]:
        if not raw.startswith("---\n"):
            return {}, raw.strip()
        parts = raw.split("---", 2)
        if len(parts) < 3:
            return {}, raw.strip()
        metadata = _parse_front_matter(parts[1])
        return metadata, parts[2].strip()

    def _load_index(self) -> Dict[str, Dict[str, Any]]:
        if not self.index_path.exists():
            return {}
        try:
            return json.loads(self.index_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save_index(self) -> None:
        self.index_path.write_text(json.dumps(self.index, ensure_ascii=False, indent=2), encoding="utf-8")


def _parse_front_matter(text: str) -> Dict[str, Any]:
    metadata: Dict[str, Any] = {}
    for raw_line in text.splitlines():
        if ":" not in raw_line:
            continue
        key, value = raw_line.split(":", 1)
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            inner = value[1:-1].strip()
            metadata[key.strip()] = [item.strip() for item in inner.split(",") if item.strip()]
        else:
            metadata[key.strip()] = value
    return metadata


def _terms(text: str) -> set[str]:
    return {term.lower() for term in re.findall(r"[\w\u4e00-\u9fff]+", text or "")}


def _score(query_terms: set[str], text: str) -> float:
    if not query_terms:
        return 1.0
    haystack_terms = _terms(text)
    if not haystack_terms:
        return 0.0
    return len(query_terms & haystack_terms) / len(query_terms)
