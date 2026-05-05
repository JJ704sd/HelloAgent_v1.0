"""Document loading and chunking for the local RAG pipeline."""

from __future__ import annotations

from pathlib import Path


def load_text_document(file_path: str | Path) -> str:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(str(path))
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_markdown(text: str, chunk_size: int = 800, chunk_overlap: int = 100) -> list[dict]:
    chunks: list[dict] = []
    heading = "General"
    current: list[str] = []

    def flush() -> None:
        nonlocal current
        content = "\n".join(current).strip()
        if content:
            chunks.append({"heading": heading, "content": content})
        current = []

    for line in (text or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            flush()
            heading = stripped.lstrip("#").strip() or "General"
            continue
        current_size = len("\n".join(current))
        if current and current_size + len(line) > chunk_size:
            overlap = "\n".join(current)[-chunk_overlap:] if chunk_overlap > 0 else ""
            flush()
            if overlap.strip():
                current.append(overlap)
        if stripped:
            current.append(line)
    flush()
    return chunks or [{"heading": heading, "content": text.strip()}] if text.strip() else []
