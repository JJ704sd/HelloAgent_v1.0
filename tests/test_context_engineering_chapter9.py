from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from hello_agents.context import ContextBuilder, ContextConfig, ContextPacket
from hello_agents.core.message import Message
from hello_agents.tools import MemoryTool, RAGTool, NoteTool, TerminalTool


ROOT = Path("tool-output/test-context-engineering") / uuid4().hex


def reset_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def test_context_builder_gathers_memory_rag_and_custom_packets():
    base = reset_dir(ROOT / "builder")
    memory = MemoryTool(user_id="chapter9", storage_path=str(base / "memory.json"))
    rag = RAGTool(knowledge_base_path=str(base / "kb"), storage_path=str(base / "rag.json"))

    memory.execute(
        "add",
        content="ECG annotation platform users need audit trails for cardiologist edits.",
        memory_type="semantic",
        importance=0.9,
    )
    rag.execute(
        "add_text",
        text="QT interval labels should preserve reviewer identity and revision timestamps.",
        document_id="ecg_rules",
    )

    builder = ContextBuilder(
        memory_tool=memory,
        rag_tool=rag,
        config=ContextConfig(max_tokens=1200, min_relevance=0.0),
    )
    context = builder.build(
        user_query="How should ECG QT interval annotation edits be tracked?",
        conversation_history=[Message("We are building an ECG platform", "user")],
        system_instructions="You are a clinical annotation engineering assistant.",
        custom_packets=[
            ContextPacket(
                content="Current task state: integrate context engineering tools.",
                relevance_score=0.8,
                metadata={"type": "task_state"},
            )
        ],
    )

    assert "[Role & Policies]" in context
    assert "[Task]" in context
    assert "[Evidence]" in context
    assert "[Context]" in context
    assert "cardiologist edits" in context
    assert "QT interval labels" in context
    assert "Current task state" in context


def test_note_tool_markdown_lifecycle_and_search():
    workspace = reset_dir(ROOT / "notes")
    notes = NoteTool(workspace=str(workspace))

    created = notes.execute(
        "create",
        title="ECG RAG rollout",
        content="## Decision\nUse RAG for guideline lookup and notes for rollout blockers.",
        note_type="task_state",
        tags=["ecg", "rag"],
    )

    note_id = created["note_id"]
    note_file = workspace / f"{note_id}.md"
    assert note_file.exists()
    assert "type: task_state" in note_file.read_text(encoding="utf-8")

    read = notes.execute("read", note_id=note_id)
    assert read["metadata"]["title"] == "ECG RAG rollout"
    assert "guideline lookup" in read["content"]

    notes.execute("update", note_id=note_id, content="Blocker cleared. Continue with ECG note routing.")
    found = notes.execute("search", query="ECG note routing", limit=5)
    assert [item["note_id"] for item in found["results"]] == [note_id]

    summary = notes.execute("summary")
    assert summary["total_notes"] == 1
    assert summary["type_distribution"]["task_state"] == 1

    deleted = notes.execute("delete", note_id=note_id)
    assert deleted["ok"] is True
    assert note_id not in notes.index
    if deleted["file_deleted"]:
        assert not note_file.exists()


def test_terminal_tool_supports_safe_jit_file_access_and_blocks_escape():
    workspace = reset_dir(ROOT / "terminal")
    (workspace / "src").mkdir()
    (workspace / "src" / "ecg.py").write_text(
        "class ECGAnnotator:\n    pass\n\n# TODO: validate QT interval labels\n",
        encoding="utf-8",
    )

    terminal = TerminalTool(workspace=str(workspace), max_output_size=2048)

    listing = terminal.execute("ls src")
    assert "ecg.py" in listing

    grep = terminal.execute("grep QT src/ecg.py")
    assert "validate QT interval" in grep

    head = terminal.execute("head -n 1 src/ecg.py")
    assert "class ECGAnnotator" in head

    denied_command = terminal.execute("rm src/ecg.py")
    assert "not allowed" in denied_command.lower()
    assert (workspace / "src" / "ecg.py").exists()

    denied_escape = terminal.execute("cat ../outside.txt")
    assert "outside workspace" in denied_escape.lower()
