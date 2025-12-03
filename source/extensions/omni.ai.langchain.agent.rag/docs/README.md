# NVIDIA RAG Agent Extension

Complete RAG (Retrieval-Augmented Generation) integration for kit-usd-agents with nvidia_rag backend.


## Features

### Document Management
- Upload documents to vector database
- Create and manage collections
- List and delete documents
- Support for multiple file formats (PDF, TXT, MD, DOCX, etc.)
- Batch processing with progress tracking

### Search & Q&A
- Semantic document search
- Question answering with citations
- Reranking for improved relevance
- Multi-collection search
- Confidence threshold filtering

### Advanced Features
- Query rewriting for better search
- Guardrails for safety
- VLM inference for image understanding
- Filter expression generator
- Query decomposition
- Document summaries



## Tools

### RAGSearchTool
- Semantic search and Q&A
- All nvidia_rag features
- Multi-collection support

### RAGIngestorTool
- Document upload and management
- Collection management
- Batch processing

## Usage

### In Chat USD UI

1. Select "RAG Chat" from dropdown → Uses RAGChatAgent (independent)
2. Select "Chat USD" from dropdown → Can route to RAGNetworkNode (via supervisor)
