"""ContextBuilder - GSSC context engineering pipeline.

The builder implements a small, production-friendly version of the
Gather-Select-Structure-Compress loop described in Chapter 9. It can pull
candidate context from MemoryTool, RAGTool, recent conversation history and
caller-provided packets, then build a stable sectioned prompt.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import math
import re
from typing import Any, Dict, List, Optional, Tuple

try:
    import tiktoken
except Exception:  # pragma: no cover - optional dependency fallback
    tiktoken = None

from ..core.message import Message


def count_tokens(text: str) -> int:
    """Estimate token count with tiktoken when available."""
    if not text:
        return 0
    if tiktoken is not None:
        try:
            encoding = tiktoken.get_encoding("cl100k_base")
            return len(encoding.encode(text))
        except Exception:
            pass

    cjk_chars = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    words = len(re.findall(r"[A-Za-z0-9_]+", text))
    return max(1, int(cjk_chars + words * 1.3))


@dataclass
class ContextPacket:
    """Candidate context item used by the GSSC pipeline."""

    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    token_count: int = 0
    relevance_score: float = 0.5

    def __post_init__(self) -> None:
        if self.token_count <= 0:
            self.token_count = count_tokens(self.content)
        self.relevance_score = max(0.0, min(1.0, float(self.relevance_score)))


@dataclass
class ContextConfig:
    """Context construction settings."""

    max_tokens: int = 8000
    reserve_ratio: float = 0.15
    min_relevance: float = 0.3
    enable_compression: bool = True
    recency_weight: float = 0.3
    relevance_weight: float = 0.7
    recent_history_limit: int = 5

    # Backward-compatible fields from the existing implementation.
    enable_mmr: bool = False
    mmr_lambda: float = 0.7
    system_prompt_template: str = ""

    def __post_init__(self) -> None:
        if not 0.0 <= self.reserve_ratio <= 1.0:
            raise ValueError("reserve_ratio must be in [0, 1]")
        if not 0.0 <= self.min_relevance <= 1.0:
            raise ValueError("min_relevance must be in [0, 1]")
        total = self.recency_weight + self.relevance_weight
        if total <= 0:
            raise ValueError("recency_weight + relevance_weight must be positive")
        self.recency_weight = self.recency_weight / total
        self.relevance_weight = self.relevance_weight / total

    def get_available_tokens(self) -> int:
        return max(1, int(self.max_tokens * (1 - self.reserve_ratio)))


class ContextBuilder:
    """Build optimized model context using Gather-Select-Structure-Compress."""

    def __init__(
        self,
        memory_tool: Any = None,
        rag_tool: Any = None,
        config: Optional[ContextConfig] = None,
    ) -> None:
        self.memory_tool = memory_tool
        self.rag_tool = rag_tool
        self.config = config or ContextConfig()

    def build(
        self,
        user_query: str,
        conversation_history: Optional[List[Message]] = None,
        system_instructions: Optional[str] = None,
        additional_packets: Optional[List[ContextPacket]] = None,
        custom_packets: Optional[List[ContextPacket]] = None,
    ) -> str:
        """Build a sectioned context string.

        ``custom_packets`` is the Chapter 9 API name. ``additional_packets`` is
        retained for compatibility with the earlier local implementation.
        """
        merged_packets = []
        if additional_packets:
            merged_packets.extend(additional_packets)
        if custom_packets:
            merged_packets.extend(custom_packets)

        packets = self._gather(
            user_query=user_query,
            conversation_history=conversation_history or [],
            system_instructions=system_instructions,
            custom_packets=merged_packets,
        )
        selected = self._select(packets, user_query, self.config.get_available_tokens())
        structured = self._structure(selected, user_query)
        return self._compress(structured, self.config.get_available_tokens())

    def evaluate_context(self, context: str, user_query: str = "") -> Dict[str, Any]:
        """Return lightweight quality metrics for a built context."""
        sections = [part for part in context.split("\n\n") if part.strip()]
        token_count = count_tokens(context)
        density = min(1.0, len(sections) / 5.0)
        relevance = self._calculate_relevance(context, user_query) if user_query else 0.0
        utilization = token_count / max(1, self.config.get_available_tokens())
        suggestions: List[str] = []
        if utilization > 0.95:
            suggestions.append("Context is near the token budget; raise min_relevance or reduce retrieved limits.")
        if relevance < self.config.min_relevance and user_query:
            suggestions.append("Context appears weakly related to the query; inspect retrieval sources.")
        if "[Evidence]" not in context:
            suggestions.append("No evidence section was included; add RAG, memory, or terminal packets when factual grounding matters.")

        return {
            "token_count": token_count,
            "budget": self.config.get_available_tokens(),
            "utilization": utilization,
            "section_count": len(sections),
            "information_density": density,
            "query_relevance": relevance,
            "suggestions": suggestions,
        }

    def _gather(
        self,
        user_query: str,
        conversation_history: List[Message],
        system_instructions: Optional[str],
        custom_packets: List[ContextPacket],
    ) -> List[ContextPacket]:
        packets: List[ContextPacket] = []

        if system_instructions:
            packets.append(
                ContextPacket(
                    content=system_instructions,
                    relevance_score=1.0,
                    metadata={"type": "instructions", "priority": "high"},
                )
            )

        packets.extend(self._memory_packets(user_query))
        packets.extend(self._rag_packets(user_query))

        for message in conversation_history[-self.config.recent_history_limit :]:
            packets.append(
                ContextPacket(
                    content=f"{message.role}: {message.content}",
                    timestamp=getattr(message, "timestamp", datetime.now()) or datetime.now(),
                    relevance_score=0.6,
                    metadata={"type": "history", "role": message.role},
                )
            )

        packets.extend(custom_packets)
        return packets

    def _memory_packets(self, query: str) -> List[ContextPacket]:
        if not self.memory_tool:
            return []
        try:
            result = self._call_tool(self.memory_tool, "search", query=query, limit=8, min_importance=0.0)
            items = result.get("results", []) if isinstance(result, dict) else []
        except Exception:
            return []

        packets: List[ContextPacket] = []
        for item in items:
            content = item.get("content", "")
            if not content:
                continue
            ts = _parse_datetime(item.get("timestamp"))
            importance = float(item.get("importance", 0.5))
            packets.append(
                ContextPacket(
                    content=f"[Memory:{item.get('memory_type', 'memory')}] {content}",
                    timestamp=ts,
                    relevance_score=max(0.2, min(1.0, importance)),
                    metadata={"type": "related_memory", "source": "memory", "memory_id": item.get("id")},
                )
            )
        return packets

    def _rag_packets(self, query: str) -> List[ContextPacket]:
        if not self.rag_tool:
            return []
        try:
            result = self._call_tool(self.rag_tool, "search", query=query, limit=5, min_score=0.0)
            items = result.get("results", []) if isinstance(result, dict) else []
        except Exception:
            return []

        packets: List[ContextPacket] = []
        for item in items:
            content = item.get("content", "")
            if not content:
                continue
            source = item.get("metadata", {}).get("document_id") or item.get("document_id") or "knowledge"
            score = float(item.get("score", 0.5))
            packets.append(
                ContextPacket(
                    content=f"[Knowledge:{source}] {content}",
                    relevance_score=max(0.2, min(1.0, score)),
                    metadata={"type": "knowledge_base", "source": "rag", "document_id": source},
                )
            )
        return packets

    def _call_tool(self, tool: Any, action: str, **kwargs: Any) -> Dict[str, Any]:
        if hasattr(tool, "execute"):
            return tool.execute(action, **kwargs)
        response = tool.run({"action": action, **kwargs})
        return getattr(response, "data", response)

    def _select(
        self,
        packets: List[ContextPacket],
        user_query: str,
        available_tokens: int,
    ) -> List[ContextPacket]:
        system_packets = [p for p in packets if p.metadata.get("type") == "instructions"]
        candidates = [p for p in packets if p.metadata.get("type") != "instructions"]

        scored: List[Tuple[float, ContextPacket]] = []
        for packet in candidates:
            calculated = self._calculate_relevance(packet.content, user_query)
            if packet.relevance_score == 0.5:
                packet.relevance_score = calculated
            else:
                packet.relevance_score = max(packet.relevance_score, calculated)
            if packet.relevance_score < self.config.min_relevance:
                continue
            recency = self._calculate_recency(packet.timestamp)
            score = self.config.relevance_weight * packet.relevance_score + self.config.recency_weight * recency
            scored.append((score, packet))

        scored.sort(key=lambda item: item[0], reverse=True)

        selected: List[ContextPacket] = []
        used_tokens = 0
        for packet in system_packets:
            if used_tokens + packet.token_count <= available_tokens:
                selected.append(packet)
                used_tokens += packet.token_count

        for _, packet in scored:
            if used_tokens + packet.token_count > available_tokens:
                continue
            selected.append(packet)
            used_tokens += packet.token_count
        return selected

    def _structure(self, selected_packets: List[ContextPacket], user_query: str) -> str:
        sections: List[str] = []

        instructions = [p.content for p in selected_packets if p.metadata.get("type") == "instructions"]
        if instructions:
            sections.append("[Role & Policies]\n" + "\n".join(instructions))

        sections.append(f"[Task]\n{user_query}")

        state_packets = [p for p in selected_packets if p.metadata.get("type") in {"task_state", "note"}]
        if state_packets:
            sections.append("[State]\n" + "\n\n".join(p.content for p in state_packets))

        evidence_packets = [
            p
            for p in selected_packets
            if p.metadata.get("type") in {"knowledge_base", "related_memory", "retrieval", "tool_result", "terminal"}
        ]
        if evidence_packets:
            sections.append("[Evidence]\n" + "\n---\n".join(p.content for p in evidence_packets))

        history_packets = [p for p in selected_packets if p.metadata.get("type") == "history"]
        other_packets = [
            p
            for p in selected_packets
            if p.metadata.get("type") not in {"instructions", "task_state", "note", "knowledge_base", "related_memory", "retrieval", "tool_result", "terminal", "history"}
        ]
        context_parts = [p.content for p in history_packets + other_packets]
        if context_parts:
            sections.append("[Context]\n" + "\n".join(context_parts))

        sections.append("[Output]\nProvide an accurate answer grounded in the supplied context. State assumptions and next actions when useful.")
        return "\n\n".join(sections)

    def _compress(self, context: str, max_tokens: int) -> str:
        if not self.config.enable_compression or count_tokens(context) <= max_tokens:
            return context

        sections = [section for section in context.split("\n\n") if section.strip()]
        kept: List[str] = []
        used = 0
        for section in sections:
            section_tokens = count_tokens(section)
            if used + section_tokens <= max_tokens:
                kept.append(section)
                used += section_tokens
                continue
            remaining = max_tokens - used
            if remaining > 20:
                kept.append(_truncate_to_tokens(section, remaining) + "\n[... compressed ...]")
            break
        return "\n\n".join(kept)

    def _calculate_relevance(self, content: str, query: str) -> float:
        query_terms = _terms(query)
        if not query_terms:
            return 0.0
        content_terms = _terms(content)
        if not content_terms:
            return 0.0
        overlap = len(query_terms & content_terms)
        return min(1.0, overlap / len(query_terms))

    def _calculate_recency(self, timestamp: datetime) -> float:
        age_hours = max((datetime.now() - timestamp).total_seconds() / 3600, 0.0)
        return max(0.1, min(1.0, math.exp(-0.1 * age_hours / 24)))


def _terms(text: str) -> set[str]:
    return {term.lower() for term in re.findall(r"[\w\u4e00-\u9fff]+", text) if term.strip()}


def _parse_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            pass
    return datetime.now()


def _truncate_to_tokens(text: str, max_tokens: int) -> str:
    if count_tokens(text) <= max_tokens:
        return text
    words = text.split()
    if words:
        return " ".join(words[:max_tokens])
    return text[: max_tokens * 2]
