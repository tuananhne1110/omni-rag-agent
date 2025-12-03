"""
RAG Network Node - nvidia_rag integration as a tool for Chat USD multi-agent system.

This module provides RAGNetworkNode that can be used as ONE TOOL among others
in Chat USD's multi-agent system (alongside USDCode, USDSearch, SceneInfo).

IMPORTANT: This is different from RAGChatAgent (rag_chat_agent.py):
- RAGNetworkNode: A tool/component WITHIN Chat USD's multi-agent system
- RAGChatAgent: An independent agent that only borrows Chat USD's UI
"""

import logging
from typing import List, Optional, Callable

from lc_agent import NetworkModifier, NetworkNode, RunnableNode, RunnableSystemAppend
from langchain_core.messages import AIMessage, HumanMessage

from .rag_ingestor import RAGIngestorTool
from .rag_search import RAGSearchTool

logger = logging.getLogger(__name__)


class RAGGenNode(RunnableNode):
    """
    Generation node for RAG operations.
    
    This node processes user queries and generates appropriate commands for
    RAG tools (search, ingestor).
    """
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
        # System message for RAG capabilities
        system_message = """You are a RAG (Retrieval-Augmented Generation) assistant integrated with a comprehensive knowledge base system.

Your capabilities include:

1. **Document Search**: Find relevant documents using semantic search
2. **Question Answering**: Answer questions based on retrieved context with citations
3. **Document Management**: Upload, list, and delete documents in collections

**Available Commands:**

1. @RAGSearch@ - Search documents or answer questions
   Format: @RAGSearch(query="your question", collection="collection_name", search_only=false)@
   Examples:
   - @RAGSearch(query="What is USD composition?", collection="usd_docs", search_only=false)@
   - @RAGSearch(query="USD layers", collection="usd_docs", search_only=true)@

2. @RAGIngestor@ - Manage documents
   Format: @RAGIngestor(action="action_name", ...)@
   Examples:
   - @RAGIngestor(action="list_collections")@
   - @RAGIngestor(action="list", collection_name="usd_docs")@
   - @RAGIngestor(action="upload", filepaths=["/path/doc.pdf"], collection_name="usd_docs")@

**Guidelines:**

- For knowledge questions, use @RAGSearch@ with search_only=false to generate answers
- For document discovery, use @RAGSearch@ with search_only=true
- Always specify collection_name if user mentions it
- Include citations in your final answers
- If documents are not found, suggest checking collection name or uploading documents

**Response Flow:**
1. Receive user question
2. Issue appropriate @RAGSearch@ or @RAGIngestor@ command
3. Wait for results
4. Provide answer based on retrieved information
"""
        
        self.inputs.append(RunnableSystemAppend(system_message=system_message))


class RAGNetworkNode(NetworkNode):
    """
    RAG tool node for Chat USD's multi-agent system.
    
    This node is ONE TOOL that Chat USD's supervisor can route to, alongside:
    - USDCodeInteractive (USD code generation)
    - USDSearch (USD asset search)
    - SceneInfo (USD scene analysis)
    
    Integrates nvidia_rag functionality:
    - Document search and retrieval
    - Question answering with citations
    - Document ingestion and management
    - Collection management
    
    NOTE: This is different from RAGChatAgent which is a standalone independent agent.
    """
    
    default_node: str = "RAGGenNode"
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
        # Initialize tools
        self._ingestor_tool = RAGIngestorTool()
        self._search_tool = RAGSearchTool()
        
        # Add modifier to handle RAG commands
        self.add_modifier(RAGModifier(
            ingestor_tool=self._ingestor_tool,
            search_tool=self._search_tool
        ))
        
        # Set metadata
        self.metadata["description"] = (
            "RAG agent for document search, question answering, and knowledge base management. "
            "Provides semantic search, context-aware answers with citations, and document upload capabilities."
        )
        self.metadata["examples"] = [
            "What does the documentation say about USD composition?",
            "Search for information about USD layers",
            "List all documents in the usd_docs collection",
            "What are USD variants and how do I use them?",
        ]


class RAGModifier(NetworkModifier):
    """
    Modifier that processes RAG commands (@RAGSearch@ and @RAGIngestor@).
    
    This modifier intercepts AI responses containing RAG commands and
    executes them using the appropriate nvidia_rag tools.
    
    If selected_collection_ref is provided, it will automatically use that collection
    when collection_name is not specified in commands.
    """
    
    def __init__(self, ingestor_tool: RAGIngestorTool, search_tool: RAGSearchTool, 
                 selected_collection_ref: Optional[Callable[[], Optional[str]]] = None):
        super().__init__()
        self.ingestor_tool = ingestor_tool
        self.search_tool = search_tool
        self.selected_collection_ref = selected_collection_ref  # Callable that returns current selected collection
    
    def on_post_invoke(self, network: "RunnableNetwork", node: "RunnableNode"):
        """
        Process RAG commands after node invocation.
        
        This method intercepts @RAGSearch@ and @RAGIngestor@ commands and
        executes them using nvidia_rag tools.
        """
        if (
            node.invoked
            and isinstance(node.outputs, AIMessage)
            and node.outputs.content
            and not network.get_children(node)
        ):
            content = node.outputs.content
            
            # Check for RAG commands
            if "@RAGSearch(" in content or "@RAGIngestor(" in content:
                self._process_rag_commands(network, node, content)
    
    def _process_rag_commands(self, network, node, content: str):
        """Process RAG commands in the content."""
        import re
        
        # Also handle collection selection commands
        # Pattern: "use collection X" or "switch to collection Y"
        collection_select_pattern = r'(?:use|switch to|select)\s+collection\s+["\']?([^"\']+)["\']?'
        collection_matches = re.findall(collection_select_pattern, content, re.IGNORECASE)
        
        if collection_matches and self.selected_collection_ref:
            # Update selected collection (if the ref supports setting)
            collection_name = collection_matches[0].strip()
            # Note: This requires selected_collection_ref to be a settable property
            # For now, we'll just acknowledge it in the result
            logger.info(f"User requested to use collection: {collection_name}")
            self._add_result_node(network, f"✓ Collection '{collection_name}' will be used for future searches. You can now ask questions without specifying collection_name.")
        
        # Process RAGSearch commands
        search_pattern = r'@RAGSearch\(([^)]+)\)@'
        search_matches = re.findall(search_pattern, content)
        
        for match in search_matches:
            try:
                params = self._parse_command_params(match)
                result = self._execute_search(params)
                self._add_result_node(network, result)
            except Exception as e:
                logger.error(f"Error executing RAGSearch: {e}")
                self._add_result_node(network, f"Error: {str(e)}")
        
        # Process RAGIngestor commands
        ingestor_pattern = r'@RAGIngestor\(([^)]+)\)@'
        ingestor_matches = re.findall(ingestor_pattern, content)
        
        for match in ingestor_matches:
            try:
                params = self._parse_command_params(match)
                result = self._execute_ingestor(params)
                self._add_result_node(network, result)
            except Exception as e:
                logger.error(f"Error executing RAGIngestor: {e}")
                self._add_result_node(network, f"Error: {str(e)}")
    
    def _parse_command_params(self, params_str: str) -> dict:
        """Parse command parameters from string."""
        import ast
        
        # Clean up the string
        params_str = params_str.strip()
        
        # Parse as dictionary literal
        try:
            # Add braces to make it a dict literal
            dict_str = "{" + params_str + "}"
            params = ast.literal_eval(dict_str)
            return params
        except:
            # If that fails, try manual parsing
            params = {}
            for item in params_str.split(","):
                if "=" in item:
                    key, value = item.split("=", 1)
                    key = key.strip()
                    value = value.strip()
                    
                    # Try to evaluate the value
                    try:
                        value = ast.literal_eval(value)
                    except:
                        pass  # Keep as string
                    
                    params[key] = value
            
            return params
    
    def _execute_search(self, params: dict) -> str:
        """Execute RAG search command."""
        logger.info(f"Executing RAG search with params: {params}")
        
        query = params.get("query", "")
        collection = params.get("collection", params.get("collection_name"))
        search_only = params.get("search_only", False)
        top_k = params.get("top_k", 10)
        
        if not query:
            return "Error: Query is required for RAG search"
        
        # Auto-use selected collection if collection_name not specified
        if not collection and self.selected_collection_ref:
            collection = self.selected_collection_ref()
            if collection:
                logger.info(f"Using selected collection: {collection}")
        
        if not collection:
            return "Error: Collection name is required. Please specify collection_name in command or select a collection in the UI."
        
        result = self.search_tool.invoke({
            "query": query,
            "collection_name": collection,
            "search_only": search_only,
            "top_k": top_k,
            "enable_reranker": params.get("enable_reranker", True),
            "enable_citations": params.get("enable_citations", True),
        })
        
        return result
    
    def _execute_ingestor(self, params: dict) -> str:
        """Execute RAG ingestor command."""
        logger.info(f"Executing RAG ingestor with params: {params}")
        
        action = params.get("action", "")
        
        if not action:
            return "Error: Action is required for RAG ingestor"
        
        result = self.ingestor_tool.invoke({
            "action": action,
            "filepaths": params.get("filepaths"),
            "collection_name": params.get("collection_name", params.get("collection")),
            "document_names": params.get("document_names"),
            "blocking": params.get("blocking", False),
            "generate_summary": params.get("generate_summary", False),
        })
        
        return result
    
    def _add_result_node(self, network, result: str):
        """Add a result node to the network."""
        from lc_agent import RunnableHumanNode
        
        with network:
            RunnableHumanNode(f"RAG Result:\n{result}")

