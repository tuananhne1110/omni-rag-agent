# NVIDIA RAG Agent - Technical Overview

## Architecture

The NVIDIA RAG Agent extension provides a complete integration of `nvidia_rag` into the Kit USD Agents framework. It consists of three main components:

### 1. RAG Ingestor Tool (`rag_ingestor.py`)

A LangChain tool that wraps `nvidia_rag.ingestor_server.main.NvidiaRAGIngestor`:

```
RAGIngestorTool
├── upload_documents()
├── list_documents()
├── delete_documents()
├── create_collection()
└── list_collections()
```

**Capabilities:**
- Document upload with NV-Ingest processing
- PDF extraction (text, tables, charts, images)
- Vector embedding generation
- Metadata management
- Batch processing
- Asynchronous ingestion

### 2. RAG Search Tool (`rag_search.py`)

A LangChain tool that wraps `nvidia_rag.rag_server.main.NvidiaRAG`:

```
RAGSearchTool
├── search_documents()      # Semantic search only
└── generate_answer()       # QA with citations
```

**Capabilities:**
- Semantic vector search
- Query rewriting
- Document reranking
- Citation generation
- Multi-collection search
- Context-aware answers

### 3. RAG Network Node (`rag_network_node.py`)

LC Agent network nodes for integration with ChatUSD:

```
RAGNetworkNode
├── RAGGenNode           # Generation node with system prompt
└── RAGModifier          # Command processor (@RAGSearch@, @RAGIngestor@)
```

**Capabilities:**
- Conversational interface
- Multi-agent integration
- Command parsing and execution
- Result formatting
- Supervisor routing compatible

## Integration with nvidia_rag

### Ingestor Server Integration

```python
from nvidia_rag.ingestor_server.main import NvidiaRAGIngestor

ingestor = NvidiaRAGIngestor(mode=SERVER_MODE)

# Upload documents
await ingestor.upload_documents(
    filepaths=["/path/to/doc.pdf"],
    collection_name="my_docs",
    blocking=True
)
```

**Features from nvidia_rag:**
- NV-Ingest document processing
- Multi-format support (PDF, TXT, DOCX, MD, etc.)
- Chunk splitting and overlap
- Custom metadata support
- Vector database storage (Milvus/Elasticsearch)

### RAG Server Integration

```python
from nvidia_rag.rag_server.main import NvidiaRAG

rag_client = NvidiaRAG()

# Generate answer
generator = rag_client.generate(
    messages=[{"role": "user", "content": "What is USD?"}],
    collection_names=["usd_docs"],
    enable_citations=True
)
```

**Features from nvidia_rag:**
- NVIDIA NIM LLM integration
- NVIDIA NIM embedding models
- NVIDIA reranking models
- Streaming responses
- Citation tracking
- Query rewriting
- Guardrails (optional)

## Configuration

Extension settings are configured in `extension.toml`:

```toml
# Vector Database
exts."omni.ai.langchain.agent.rag".vdb_endpoint = "http://localhost:19530"
exts."omni.ai.langchain.agent.rag".default_collection = "knowledge_base"

# RAG Features
exts."omni.ai.langchain.agent.rag".enable_reranker = true
exts."omni.ai.langchain.agent.rag".enable_citations = true
exts."omni.ai.langchain.agent.rag".top_k = 10

# Ingestor
exts."omni.ai.langchain.agent.rag".ingestor.chunk_size = 1024
exts."omni.ai.langchain.agent.rag".ingestor.chunk_overlap = 150
```

## Data Flow

### Document Upload Flow

```
User Input → RAGIngestorTool → NvidiaRAGIngestor
    ↓
Document Processing (NV-Ingest)
    ↓
Chunk Splitting
    ↓
Embedding Generation (NVIDIA NIM)
    ↓
Vector Database Storage (Milvus/ES)
```

### Question Answering Flow

```
User Query → RAGSearchTool → NvidiaRAG
    ↓
Query Embedding (NVIDIA NIM)
    ↓
Vector Search (Top K candidates)
    ↓
Reranking (NVIDIA Reranker)
    ↓
Context Assembly
    ↓
LLM Generation (NVIDIA NIM)
    ↓
Answer + Citations
```

## Extension Points

### Custom Tools

You can create custom tools that use the RAG infrastructure:

```python
from omni.ai.langchain.agent.rag import RAGSearchTool

class CustomRAGTool(RAGSearchTool):
    def _run(self, query: str, **kwargs):
        # Custom logic
        result = super()._run(query, **kwargs)
        # Post-process result
        return result
```

### Custom Modifiers

Add custom processing to RAG results:

```python
from lc_agent import NetworkModifier

class CustomRAGModifier(NetworkModifier):
    def on_post_invoke(self, network, node):
        # Custom post-processing
        pass
```

## Dependencies

### Required

- `nvidia_rag` - Core RAG functionality
- `lc_agent` - LC Agent framework
- `langchain_core` - LangChain base classes
- Vector database (Milvus or Elasticsearch)

### Optional

- NVIDIA NIM endpoints (or use API Catalog)
- MinIO for document metadata storage
- Redis for task management

## Performance Considerations

### Vector Database

- **Milvus**: Best for large-scale deployments (millions of vectors)
- **Elasticsearch**: Good for hybrid search (vector + text)

### Embedding Models

- NVIDIA NIM embeddings provide high quality at 2048 dimensions
- Consider batch size for bulk uploads

### Reranking

- Reranking improves relevance by 20-30% but adds latency
- Balance `vdb_top_k` vs `reranker_top_k` for performance

## Troubleshooting

### Common Issues

1. **"nvidia_rag not installed"**
   - Solution: `pip install nvidia_rag`

2. **"Vector database connection failed"**
   - Check `vdb_endpoint` setting
   - Ensure Milvus/Elasticsearch is running

3. **"NVIDIA API key not found"**
   - Set `NVIDIA_API_KEY` environment variable
   - Or configure local NIM endpoints

4. **"Document upload failed"**
   - Check file paths are absolute
   - Verify file format is supported
   - Check NV-Ingest service is running

## Next Steps

- See [README.md](README.md) for usage examples
- See [CHANGELOG.md](CHANGELOG.md) for version history
- Check `nvidia_rag` documentation for advanced features

