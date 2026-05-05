"""Memory + RAG tool demo.

This example is offline-friendly: it exercises the tools directly without
requiring an LLM API key.  You can still register the same tools on a
SimpleAgent/ReActAgent and let function calling invoke them.
"""

from hello_agents import ToolRegistry
from hello_agents.tools import MemoryTool, RAGTool


def main() -> None:
    registry = ToolRegistry()
    memory = MemoryTool(user_id="demo-user", storage_path="./memory_data/demo_memory.json")
    rag = RAGTool(knowledge_base_path="./knowledge_base", storage_path="./memory_data/demo_rag.json")

    registry.register_tool(memory)
    registry.register_tool(rag)

    memory.execute(
        "add",
        content="User is learning ECG annotation and often checks lead II R peaks first.",
        memory_type="semantic",
        importance=0.8,
    )
    rag.execute(
        "add_text",
        text="WFDB records are commonly stored as paired .hea and .dat files.",
        document_id="wfdb-basics",
    )

    print(memory.execute("search", query="lead II R peaks", limit=1))
    print(rag.execute("ask", question="How are WFDB records stored?", limit=1))
    print("Registered tools:", registry.list_tools())


if __name__ == "__main__":
    main()
