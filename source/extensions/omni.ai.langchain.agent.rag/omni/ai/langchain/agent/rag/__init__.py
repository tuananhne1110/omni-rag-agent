"""NVIDIA RAG Agent - Full nvidia_rag integration for kit-usd-agents."""

__version__ = "1.0.0"

from .extension import RAGExtension

try:
    from .rag_ingestor import RAGIngestorTool
    from .rag_search import RAGSearchTool
    from .rag_network_node import RAGNetworkNode, RAGGenNode
    from .rag_chat_agent import RAGChatAgent, RAGChatNode
except ImportError as e:
    import sys
    sys.stderr.write(f"[RAG EXTENSION] Warning: Failed to import some components in __init__.py: {e}\n")
    sys.stderr.flush()

__all__ = [
    "RAGExtension",  
    "RAGIngestorTool",
    "RAGSearchTool",
    "RAGNetworkNode",
    "RAGGenNode",
    "RAGChatAgent",
    "RAGChatNode",
]

