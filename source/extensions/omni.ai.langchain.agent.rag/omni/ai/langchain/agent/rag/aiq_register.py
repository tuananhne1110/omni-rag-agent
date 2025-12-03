"""
AgentIQ Registration for NVIDIA RAG Agent.

This module registers RAG functionality with AgentIQ, making it available
to other agents and the UI.
"""

import logging
from typing import Optional
from pydantic import Field

try:
    from omni.ai.aiq import Builder, register_function
    from omni.ai.aiq.types import LLMFrameworkEnum
    from omni.ai.aiq.agent.lc_agent import LCAgentFunction
    AIQ_AVAILABLE = True
except ImportError:
    AIQ_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("AgentIQ not available, skipping RAG agent registration")

if AIQ_AVAILABLE:
    from omni.ai.aiq.config import BaseConfig
    
    logger = logging.getLogger(__name__)
    
    
    class RAGAgentConfig(BaseConfig, name="RAG_Agent"):
        """Configuration for RAG Agent."""
        
        name: str = "RAG_Agent"
        display_name: str = "NVIDIA RAG Agent"
        description: str = "Retrieval-Augmented Generation for document search and knowledge-based QA"
        
        # Vector Database settings
        vdb_endpoint: Optional[str] = Field(
            default="http://localhost:19530",
            description="Vector database endpoint URL (Milvus or Elasticsearch)"
        )
        default_collection: Optional[str] = Field(
            default="knowledge_base",
            description="Default collection name for document storage"
        )
        
        # Core RAG features
        enable_reranker: bool = Field(
            default=True,
            description="Enable document reranking for improved relevance"
        )
        enable_citations: bool = Field(
            default=True,
            description="Include source citations in generated answers"
        )
        top_k: int = Field(
            default=10,
            description="Number of documents to retrieve after reranking (reranker_top_k)"
        )
        vdb_top_k: int = Field(
            default=40,
            description="Number of candidates to retrieve from vector database before reranking"
        )
        
        # Advanced RAG features
        enable_query_rewriting: bool = Field(
            default=False,
            description="Enable query rewriting for improved search results"
        )
        enable_guardrails: bool = Field(
            default=False,
            description="Enable guardrails for query/response safety"
        )
        enable_vlm_inference: bool = Field(
            default=False,
            description="Enable visual language model for image understanding in documents"
        )
        enable_filter_generator: bool = Field(
            default=False,
            description="Enable automatic filter expression generation from natural language"
        )
        enable_query_decomposition: bool = Field(
            default=False,
            description="Enable query decomposition for complex multi-part queries"
        )
        
        # Filtering
        confidence_threshold: float = Field(
            default=0.0,
            ge=0.0,
            le=1.0,
            description="Minimum confidence score threshold for documents (0.0 to 1.0)"
        )
        
        # Generation parameters
        temperature: float = Field(
            default=0.0,
            ge=0.0,
            le=1.0,
            description="Sampling temperature for text generation (0.0 = deterministic)"
        )
        top_p: float = Field(
            default=1.0,
            ge=0.1,
            le=1.0,
            description="Top-p sampling mass for text generation"
        )
        max_tokens: int = Field(
            default=32768,
            ge=0,
            description="Maximum number of tokens to generate"
        )
        
        # Ingestor settings
        chunk_size: int = Field(
            default=1024,
            description="Size of text chunks for document splitting"
        )
        chunk_overlap: int = Field(
            default=150,
            description="Overlap between consecutive chunks"
        )
    
    
    @register_function(config_type=RAGAgentConfig, framework_wrappers=[LLMFrameworkEnum.LANGCHAIN])
    async def rag_agent_function(config: RAGAgentConfig, builder: Builder):
        """
        Register NVIDIA RAG Agent with AgentIQ.
        
        This function creates an LC Agent network node that provides full RAG
        capabilities including document ingestion, search, and question answering.
        """
        if LCAgentFunction is None:
            logger.warning("LangChain agent framework not available, skipping RAG agent registration")
            return
        
        try:
            from .rag_network_node import RAGNetworkNode, RAGGenNode
            
            # Log registration
            logger.info(f"Registering RAG Agent with config: {config.name}")
            
            # Create and yield the LCAgentFunction
            yield LCAgentFunction(
                config=config,
                builder=builder,
                lc_agent_node_type=RAGNetworkNode,
                lc_agent_node_gen_type=RAGGenNode,
                hidden=False,  # Make visible in AgentIQ UI
            )
            
            logger.info("RAG Agent registered successfully with AgentIQ")
            
        except Exception as e:
            logger.error(f"Failed to register RAG Agent with AgentIQ: {e}")
            raise
    
    
    class RAGIngestorConfig(BaseConfig, name="RAG_Ingestor"):
        """Configuration for RAG Ingestor tool."""
        
        name: str = "RAG_Ingestor"
        display_name: str = "RAG Document Manager"
        description: str = "Upload and manage documents in the RAG knowledge base"
        
        vdb_endpoint: Optional[str] = Field(
            default="http://localhost:19530",
            description="Vector database endpoint URL"
        )
        default_collection: Optional[str] = Field(
            default="knowledge_base",
            description="Default collection for document uploads"
        )
    
    
    @register_function(config_type=RAGIngestorConfig, framework_wrappers=[LLMFrameworkEnum.LANGCHAIN])
    async def rag_ingestor_function(config: RAGIngestorConfig, builder: Builder):
        """
        Register RAG Ingestor tool with AgentIQ.
        
        This exposes document management capabilities as a standalone tool.
        """
        try:
            from .rag_ingestor import RAGIngestorTool
            
            logger.info(f"Registering RAG Ingestor tool: {config.name}")
            
            # Create tool instance
            tool = RAGIngestorTool()
            
            # Register with builder
            builder.add_tool(tool)
            
            logger.info("✓ RAG Ingestor tool registered successfully")
            
        except Exception as e:
            logger.error(f"Failed to register RAG Ingestor tool: {e}")
            raise
    
    
    class RAGSearchConfig(BaseConfig, name="RAG_Search"):
        """Configuration for RAG Search tool."""
        
        name: str = "RAG_Search"
        display_name: str = "RAG Search & QA"
        description: str = "Search documents and answer questions using RAG"
        
        vdb_endpoint: Optional[str] = Field(
            default="http://localhost:19530",
            description="Vector database endpoint URL"
        )
        default_collection: Optional[str] = Field(
            default="knowledge_base",
            description="Default collection to search"
        )
        
        # Core RAG features
        enable_reranker: bool = Field(
            default=True,
            description="Enable reranking for better results"
        )
        enable_citations: bool = Field(
            default=True,
            description="Include citations in answers"
        )
        top_k: int = Field(
            default=10,
            description="Number of documents to retrieve after reranking"
        )
        vdb_top_k: int = Field(
            default=40,
            description="Number of candidates to retrieve from vector database"
        )
        
        # Advanced RAG features
        enable_query_rewriting: bool = Field(
            default=False,
            description="Enable query rewriting for improved search"
        )
        enable_guardrails: bool = Field(
            default=False,
            description="Enable guardrails for query/response safety"
        )
        enable_vlm_inference: bool = Field(
            default=False,
            description="Enable visual language model for image understanding"
        )
        enable_filter_generator: bool = Field(
            default=False,
            description="Enable automatic filter expression generation"
        )
        enable_query_decomposition: bool = Field(
            default=False,
            description="Enable query decomposition for complex queries"
        )
        
        # Filtering
        confidence_threshold: float = Field(
            default=0.0,
            ge=0.0,
            le=1.0,
            description="Minimum confidence score threshold (0.0 to 1.0)"
        )
        
        # Generation parameters
        temperature: float = Field(
            default=0.0,
            ge=0.0,
            le=1.0,
            description="Sampling temperature (0.0 = deterministic)"
        )
        top_p: float = Field(
            default=1.0,
            ge=0.1,
            le=1.0,
            description="Top-p sampling mass"
        )
        max_tokens: int = Field(
            default=32768,
            ge=0,
            description="Maximum tokens to generate"
        )
    
    
    @register_function(config_type=RAGSearchConfig, framework_wrappers=[LLMFrameworkEnum.LANGCHAIN])
    async def rag_search_function(config: RAGSearchConfig, builder: Builder):
        """
        Register RAG Search tool with AgentIQ.
        
        This exposes search and QA capabilities as a standalone tool.
        """
        try:
            from .rag_search import RAGSearchTool
            
            logger.info(f"Registering RAG Search tool: {config.name}")
            
            # Create tool instance
            tool = RAGSearchTool()
            
            # Register with builder
            builder.add_tool(tool)
            
            logger.info("✓ RAG Search tool registered successfully")
            
        except Exception as e:
            logger.error(f"Failed to register RAG Search tool: {e}")
            raise

