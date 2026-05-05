from pathlib import Path
import uuid

from hello_agents.memory import MemoryManager
from hello_agents.memory.rag import RAGPipeline
from hello_agents.tools import MemoryTool, RAGTool, ToolRegistry


def _test_path(name: str) -> Path:
    base = Path("tool-output/test-memory-rag")
    base.mkdir(parents=True, exist_ok=True)
    return base / f"{name}-{uuid.uuid4().hex}.json"


def test_memory_manager_add_search_forget_and_consolidate():
    manager = MemoryManager(user_id="user-1", storage_path=_test_path("memory-manager"))

    low_id = manager.add_memory("temporary ECG panel state", "working", importance=0.1)
    high_id = manager.add_memory(
        "Patient P001 prefers reviewing lead II R peaks before export",
        "working",
        importance=0.9,
        metadata={"patient_id": "P001", "record_id": "100"},
    )

    results = manager.retrieve_memories("lead II R peaks", memory_types=["working"])
    assert results[0].id == high_id

    consolidated = manager.consolidate_memories(
        from_type="working",
        to_type="episodic",
        importance_threshold=0.8,
    )
    assert consolidated == 1
    assert manager.get_memory(high_id).memory_type == "episodic"

    removed = manager.forget_memories(strategy="importance_based", threshold=0.2)
    assert removed == 1
    assert manager.get_memory(low_id) is None


def test_memory_tool_uses_tutorial_execute_api():
    tool = MemoryTool(user_id="user-1", storage_path=_test_path("memory-tool"))

    add_result = tool.execute(
        "add",
        content="User is learning ECG annotation with WFDB records",
        memory_type="semantic",
        importance=0.8,
    )
    search_result = tool.execute("search", query="WFDB annotation", limit=1)

    assert "memory_id" in add_result
    assert search_result["results"][0]["memory_type"] == "semantic"
    assert "WFDB" in search_result["results"][0]["content"]


def test_rag_pipeline_indexes_text_and_returns_source():
    pipeline = RAGPipeline(storage_path=_test_path("rag-pipeline"))

    pipeline.add_text(
        "WFDB import requires paired .hea and .dat files for each ECG record.",
        document_id="wfdb-guide",
        metadata={"source": "guide.md"},
    )

    results = pipeline.search("How do I import WFDB files?", limit=1)
    assert results[0]["document_id"] == "wfdb-guide"
    assert results[0]["source"] == "guide.md"


def test_rag_tool_registers_and_answers_with_context():
    tool = RAGTool(storage_path=_test_path("rag-tool"))
    registry = ToolRegistry()
    registry.register_tool(tool)

    tool.execute(
        "add_text",
        text="QRS duration is measured from the start of Q wave to the end of S wave.",
        document_id="qrs-note",
    )
    answer = tool.execute("ask", question="What is QRS duration?", limit=1)

    assert "rag" in registry.list_tools()
    assert "QRS duration" in answer["answer"]
    assert answer["sources"][0]["document_id"] == "qrs-note"
