# Models, Startup & UI Guide

> **Quick Links:**
> - [Models](#-models-đang-sử-dụng) - Models được sử dụng
> - [Startup](#-cách-khởi-động) - Cách khởi động extension
> - [UI Integration](#-ui-integration) - AgentIQ UI configuration
> - [Remote NIM Setup](#-remote-nim-setup) - NIM trên workstation, Isaac Sim trên laptop

## 📊 Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    Kit USD Agents                           │
│                                                             │
│  ┌─────────────────────────────────────────────────────┐    │
│  │      omni.ai.langchain.agent.rag Extension          │    │
│  │                                                     │    │
│  │  ┌──────────────┐  ┌─────────────┐  ┌─────────────┐ │    │
│  │  │ RAGIngestor  │  │ RAGSearch   │  │ RAGNetwork  │ │    │
│  │  │    Tool      │  │    Tool     │  │    Node     │ │    │
│  │  └──────┬───────┘  └──────┬──────┘  └──────┬──────┘ │    │
│  │         │                 │                │        │    │
│  │         └─────────────────┴────────────────┘        │    │
│  │                        │                            │    │
│  │                        ▼                            │    │
│  │              ┌────────────────┐                     │    │
│  │              │  nvidia_rag    │                     │    │
│  │              └────────────────┘                     │    │
│  └─────────────────────────────────────────────────────┘    │
│                        │                                    │
└────────────────────────┼────────────────────────────────────┘
                         │
         ┌───────────────┼───────────────┐
         │               │               │
         ▼               ▼               ▼
    ┌─────────┐   ┌──────────┐   ┌─────────────┐
    │  Milvus │   │  NVIDIA  │   │   AgentIQ   │
    │   VDB   │   │   NIM    │   │     UI      │
    └─────────┘   └──────────┘   └─────────────┘
```

## 🤖 Models Đang Sử Dụng

Extension này sử dụng **NIM (NVIDIA Inference Microservices)** models thông qua `nvidia_rag`. Tất cả models được config qua `nvidia_rag` configuration system.

### Default Models

#### 1. **LLM Model** (Text Generation)
```
Model: nvidia/llama-3.3-nemotron-super-49b-v1.5
Engine: nvidia-ai-endpoints
Purpose: Generate answers from retrieved context
Parameters:
  - max_tokens: 32768
  - temperature: 0 (deterministic)
  - top_p: 1.0
```

**Sử dụng khi:**
- Generate answers từ retrieved documents
- Question answering với context
- Response generation với citations

#### 2. **Embedding Model** (Vector Embeddings)
```
Model: nvidia/llama-3.2-nv-embedqa-1b-v2
Engine: nvidia-ai-endpoints
Dimensions: 2048
Purpose: Convert text to vectors for semantic search
```

**Sử dụng khi:**
- Upload documents (tạo embeddings)
- Search queries (embed query để search)
- Semantic similarity matching

#### 3. **Reranker Model** (Relevance Ranking)
```
Model: nvidia/llama-3.2-nv-rerankqa-1b-v2
Engine: nvidia-ai-endpoints
Purpose: Rerank search results for better relevance
```

**Sử dụng khi:**
- Rerank top K candidates từ vector search
- Improve relevance scores
- Filter low-quality results

#### 4. **Optional Models**

**Query Rewriter** (nếu enabled):
```
Model: nvidia/llama-3.3-nemotron-super-49b-v1.5
Purpose: Rewrite queries for better search results
Default: Disabled
```

**VLM** (Visual Language Model, nếu enabled):
```
Model: nvidia/llama-3.1-nemotron-nano-vl-8b-v1
Purpose: Understand images in documents
Default: Disabled
```

**Caption Model** (cho image extraction):
```
Model: nvidia/llama-3.1-nemotron-nano-vl-8b-v1
Purpose: Generate captions for images in PDFs
Default: Disabled (requires extract_images: true)
```

### Model Configuration

Models được config qua **nvidia_rag configuration system**:

#### Option 1: Environment Variables

**Dùng NVIDIA API Catalog (default, cloud-based):**

```bash
# LLM Model
export LLM_MODELNAME="nvidia/llama-3.3-nemotron-super-49b-v1.5"
export LLM_SERVERURL=""  # Empty = use NVIDIA API Catalog

# Embedding Model
export APP_EMBEDDINGS_MODELNAME="nvidia/llama-3.2-nv-embedqa-1b-v2"
export APP_EMBEDDINGS_SERVERURL=""  # Empty = use API Catalog

# Reranker Model
export APP_RANKING_MODELNAME="nvidia/llama-3.2-nv-rerankqa-1b-v2"
export APP_RANKING_SERVERURL=""  # Empty = use API Catalog

# NVIDIA API Key (required for API Catalog)
export NVIDIA_API_KEY="nvapi-..."
```

**Dùng Local NIM Endpoints (workstation deployment):**

```bash
# LLM Model - Local NIM (port 8999)
export LLM_MODELNAME="nvidia/llama-3.3-nemotron-super-49b-v1.5"
export LLM_SERVERURL="http://localhost:8999/v1"  # Local NIM endpoint

# Embedding Model - Local NIM (port 9080)
export APP_EMBEDDINGS_MODELNAME="nvidia/llama-3.2-nv-embedqa-1b-v2"
export APP_EMBEDDINGS_SERVERURL="http://localhost:9080/v1"  # Local NIM endpoint

# Reranker Model - Local NIM (port 1976)
export APP_RANKING_MODELNAME="nvidia/llama-3.2-nv-rerankqa-1b-v2"
export APP_RANKING_SERVERURL="http://localhost:1976/v1"  # Local NIM endpoint

# VLM Model - Local NIM (port 1977, optional)
export APP_VLM_SERVERURL="http://localhost:1977/v1"  # Local NIM endpoint

# Remote Workstation (nếu NIM chạy trên máy khác)
# export LLM_SERVERURL="http://workstation-ip:8999/v1"
# export APP_EMBEDDINGS_SERVERURL="http://workstation-ip:9080/v1"
# export APP_RANKING_SERVERURL="http://workstation-ip:1976/v1"
```

📖 **Xem chi tiết:** [LOCAL_NIM_DEPLOYMENT.md](LOCAL_NIM_DEPLOYMENT.md)

#### Option 2: Config File

**Dùng NVIDIA API Catalog:**

Tạo file `config.yaml`:

```yaml
llm:
  model_name: "nvidia/llama-3.3-nemotron-super-49b-v1.5"
  server_url: ""  # Empty = API Catalog
  model_engine: "nvidia-ai-endpoints"

embeddings:
  model_name: "nvidia/llama-3.2-nv-embedqa-1b-v2"
  server_url: ""
  dimensions: 2048

ranking:
  model_name: "nvidia/llama-3.2-nv-rerankqa-1b-v2"
  server_url: ""
  enable_reranker: true
```

Set environment variable:
```bash
export NVIDIA_RAG_CONFIG_PATH="/path/to/config.yaml"
```

#### Option 3: Local NIM Endpoints (Workstation Deployment)

Nếu bạn deploy NIM models trên workstation riêng (local hoặc remote):

```yaml
llm:
  model_name: "nvidia/llama-3.3-nemotron-super-49b-v1.5"
  server_url: "http://localhost:8999/v1"  # Local NIM endpoint (port 8999)
  model_engine: "nvidia-ai-endpoints"

embeddings:
  model_name: "nvidia/llama-3.2-nv-embedqa-1b-v2"
  server_url: "http://localhost:9080/v1"  # Local embedding endpoint (port 9080)

ranking:
  model_name: "nvidia/llama-3.2-nv-rerankqa-1b-v2"
  server_url: "http://localhost:1976/v1"  # Local reranker endpoint (port 1976)
```

### Model Access Methods

#### 1. **NVIDIA API Catalog** (Default - Recommended)
- ✅ No setup required
- ✅ Managed by NVIDIA
- ✅ Auto-scaling
- ⚠️ Requires NVIDIA_API_KEY
- ⚠️ Internet connection required

**Setup:**
```bash
export NVIDIA_API_KEY="nvapi-..."
# Leave server_url empty in config
```

#### 2. **Local NIM Endpoints**
- ✅ Full control
- ✅ No internet required
- ✅ Lower latency
- ⚠️ Requires GPU resources
- ⚠️ Need to deploy NIM containers

**Setup:**
```bash
# Deploy NIM containers với ports từ nims.yaml
docker run -d --gpus all -p 8999:8000 \
  -e NIM_HOST="0.0.0.0" \
  nvcr.io/nim/nvidia/llama-3.3-nemotron-super-49b-v1.5:1.13.1

# Configure server_url in config với đúng port
```

## 🚀 Cách Khởi Động Extension

### Quick Start (3 Bước)

#### 1. Prerequisites

```bash
# Install nvidia_rag
pip install nvidia_rag

# Start vector database
docker run -d -p 19530:19530 milvusdb/milvus:latest

# Set API key
export NVIDIA_API_KEY="nvapi-..."
export APP_VECTORSTORE_URL="http://localhost:19530"
```

#### 2. Enable Extension

Trong Kit config:
```toml
[dependencies]
"omni.ai.langchain.agent.rag" = {}
```

#### 3. Start Kit

Extension tự động load khi Kit starts!

### Chi Tiết Setup

#### Bước 1: Prerequisites

#### 1.1 Install nvidia_rag
```bash
pip install nvidia_rag
```

#### 1.2 Start Vector Database

**Milvus (Recommended):**
```bash
docker run -d --name milvus-standalone \
  -p 19530:19530 -p 9091:9091 \
  -v milvus_data:/var/lib/milvus \
  milvusdb/milvus:latest
```

**Elasticsearch:**
```bash
docker run -d --name elasticsearch \
  -p 9200:9200 -p 9300:9300 \
  -e "discovery.type=single-node" \
  docker.elastic.co/elasticsearch/elasticsearch:8.11.0
```

#### 1.3 Set Environment Variables

```bash
# Required: NVIDIA API Key (for API Catalog)
export NVIDIA_API_KEY="nvapi-..."

# Required: Vector Database URL
export APP_VECTORSTORE_URL="http://localhost:19530"

# Optional: Default collection
export COLLECTION_NAME="knowledge_base"

# Optional: Feature flags
export ENABLE_RERANKER="true"
export ENABLE_CITATIONS="true"
```

#### 1.4 (Optional) Start NV-Ingest

Cho advanced PDF processing:
```bash
# See nvidia_rag docs for NV-Ingest setup
docker-compose up nv-ingest
```

### Bước 2: Enable Extension trong Kit

#### 2.1 Add to Extension Dependencies

Trong Kit application config hoặc `extension.toml`:

```toml
[dependencies]
"omni.ai.langchain.agent.rag" = {}
```

#### 2.2 Build Extension

```bash
cd kit-usd-agents
./build.sh  # hoặc build command của project
```

#### 2.3 Start Kit Application

Extension sẽ tự động load khi Kit starts.

### Bước 3: Verify Startup

#### 3.1 Check Logs

Khi extension khởi động, bạn sẽ thấy logs:

```
[INFO] NVIDIA RAG Agent Extension starting up...
[INFO] RAG Search client initialized successfully
[INFO] ✓ NVIDIA RAG Agent Extension loaded successfully
[INFO]   - RAG Ingestor: Document upload and management
[INFO]   - RAG Search: Vector search and retrieval
[INFO]   - RAG Network Node: Question answering with citations
```

#### 3.2 Test Extension

```python
from omni.ai.langchain.agent.rag import RAGIngestorTool

ingestor = RAGIngestorTool()
result = ingestor.invoke({
    "action": "list_collections"
})
print(result)
```

### Startup Flow

```
1. Kit Application Starts
   ↓
2. Extension Manager loads omni.ai.langchain.agent.rag
   ↓
3. extension.py::on_startup() called
   ↓
4. Import RAG components
   - RAGIngestorTool
   - RAGSearchTool
   - RAGNetworkNode
   ↓
5. Initialize nvidia_rag clients
   - NvidiaRAGIngestor (document management)
   - NvidiaRAG (search & generation)
   ↓
6. Register with LC Agent Factory
   - RAGGenNode (hidden)
   - RAGNetworkNode (visible as "RAG")
   ↓
7. (Optional) Register with AgentIQ
   - RAGAgentConfig
   - RAGIngestorConfig
   - RAGSearchConfig
   ↓
8. Extension Ready ✓
```

## 🎨 UI Integration

Extension tích hợp với **AgentIQ UI** để cung cấp configuration interface.

### UI Structure

```
AgentIQ UI
│
├─→ Functions Tab
│   │
│   ├─→ NVIDIA RAG Agent ⭐
│   │   ├─→ Configuration Form
│   │   └─→ Available in ChatUSD
│   │
│   ├─→ RAG Document Manager
│   │   └─→ Upload/Manage Documents
│   │
│   └─→ RAG Search & QA
│       └─→ Search/Answer Questions
│
└─→ ChatUSD Integration
    └─→ RAG Agent available in conversations
```

### AgentIQ Registration

Extension tự động đăng ký 3 functions với AgentIQ:

#### 1. **RAG_Agent** (Main Agent)

**Display Name:** "NVIDIA RAG Agent"

**Description:** Retrieval-Augmented Generation for document search and knowledge-based QA

**UI Configuration Fields:**
- `vdb_endpoint`: Vector database URL
- `default_collection`: Default collection name
- `enable_reranker`: Enable/disable reranking
- `enable_citations`: Include citations in answers
- `top_k`: Number of documents to retrieve
- `chunk_size`: Document chunk size
- `chunk_overlap`: Chunk overlap
- `enable_query_rewriting`: Query rewriting (advanced)
- `enable_vlm_inference`: VLM for images (advanced)

**Access trong UI:**
```
AgentIQ → Functions → NVIDIA RAG Agent
```

#### 2. **RAG_Ingestor** (Document Manager)

**Display Name:** "RAG Document Manager"

**Description:** Upload and manage documents in the RAG knowledge base

**UI Configuration Fields:**
- `vdb_endpoint`: Vector database URL
- `default_collection`: Default collection for uploads

**Access trong UI:**
```
AgentIQ → Functions → RAG Document Manager
```

#### 3. **RAG_Search** (Search & QA)

**Display Name:** "RAG Search & QA"

**Description:** Search documents and answer questions using RAG

**UI Configuration Fields:**
- `vdb_endpoint`: Vector database URL
- `default_collection`: Default collection to search
- `enable_reranker`: Enable reranking
- `enable_citations`: Include citations

**Access trong UI:**
```
AgentIQ → Functions → RAG Search & QA
```

### UI Workflow

#### A. Configure RAG Agent

1. **Open AgentIQ UI**
   - Trong Kit application, mở AgentIQ panel
   - Navigate to Functions section

2. **Find RAG Agent**
   - Search for "NVIDIA RAG Agent" hoặc "RAG"
   - Click để configure

3. **Set Configuration**
   ```
   Vector Database:
   - Endpoint: http://localhost:19530
   - Default Collection: knowledge_base
   
   RAG Features:
   - Enable Reranker: ✓
   - Enable Citations: ✓
   - Top K: 10
   
   Document Processing:
   - Chunk Size: 1024
   - Chunk Overlap: 150
   ```

4. **Save & Activate**
   - Save configuration
   - Agent sẽ available trong ChatUSD

#### B. Use RAG trong ChatUSD

1. **Start ChatUSD**
   - Open ChatUSD interface
   - RAG agent sẽ available nếu đã configure

2. **Ask Questions**
   ```
   User: What does the documentation say about USD composition?
   
   ChatUSD: [Routes to RAG agent]
   @RAGSearch(query="USD composition", collection="knowledge_base")@
   
   [RAG searches and generates answer]
   
   ChatUSD: Based on the documentation, USD composition refers to...
   
   📚 Sources:
   1. usd_guide.pdf (relevance: 0.92)
   2. usd_glossary.pdf (relevance: 0.87)
   ```

3. **Manage Documents**
   ```
   User: List all documents in the knowledge base
   
   ChatUSD: @RAGIngestor(action="list", collection_name="knowledge_base")@
   
   [RAG lists documents]
   ```

### UI Features

#### ✅ Configuration UI
- Visual configuration forms
- Real-time validation
- Save/load configurations
- Multiple agent instances

#### ✅ Function Discovery
- Auto-discovery of registered functions
- Search and filter
- Function descriptions
- Usage examples

#### ✅ Monitoring
- Function status
- Health checks
- Usage metrics
- Error reporting

### Manual UI Registration (Nếu cần)

Nếu AgentIQ không tự động load, bạn có thể manually import:

```python
# In extension.py on_startup()
try:
    from .aiq_register import (
        rag_agent_function,
        rag_ingestor_function,
        rag_search_function
    )
    # Functions sẽ tự động register với AgentIQ
except ImportError:
    logger.warning("AgentIQ not available, skipping UI registration")
```

## 📋 Startup Checklist

### Pre-Startup

- [ ] `nvidia_rag` installed (`pip install nvidia_rag`)
- [ ] Vector database running (Milvus/Elasticsearch)
- [ ] `NVIDIA_API_KEY` set (for API Catalog)
- [ ] `APP_VECTORSTORE_URL` set
- [ ] (Optional) NV-Ingest running

### Extension Startup

- [ ] Extension added to dependencies
- [ ] Extension built successfully
- [ ] Kit application starts without errors
- [ ] Extension logs show successful initialization
- [ ] RAG tools can be imported

### Post-Startup Verification

- [ ] `RAGIngestorTool` works (list collections)
- [ ] `RAGSearchTool` works (test search)
- [ ] `RAGNetworkNode` registered with factory
- [ ] AgentIQ UI shows RAG functions (if AgentIQ available)
- [ ] Can create collections
- [ ] Can upload documents
- [ ] Can search and get answers

## 🔧 Troubleshooting

### "Models not found"

**Problem:** nvidia_rag không tìm thấy models

**Solutions:**
1. Check `NVIDIA_API_KEY` is set
2. Verify internet connection (for API Catalog)
3. Check model names in config
4. Verify server_url if using local NIM

### "Extension not loading"

**Problem:** Extension không khởi động

**Solutions:**
1. Check extension.toml dependencies
2. Verify nvidia_rag is installed
3. Check Kit application logs
4. Ensure extension is built

### "AgentIQ UI not showing"

**Problem:** RAG functions không xuất hiện trong UI

**Solutions:**
1. Verify AgentIQ extension is enabled
2. Check aiq_register.py imports
3. Review AgentIQ logs
4. Try manual registration

### "Vector database connection failed"

**Problem:** Không connect được vector database

**Solutions:**
1. Verify Milvus/Elasticsearch is running
2. Check `APP_VECTORSTORE_URL` is correct
3. Test connection: `curl http://localhost:19530/`
4. Check firewall/network settings

## 🌐 Remote NIM Setup (NIM trên Workstation, Isaac Sim trên Laptop)

Nếu bạn muốn chạy NIM models trên workstation riêng và Isaac Sim trên laptop:

📖 **Xem hướng dẫn chi tiết:**
- [REMOTE_NIM_QUICKSTART.md](REMOTE_NIM_QUICKSTART.md) - ⚡ Quick start guide
- [LOCAL_NIM_DEPLOYMENT.md](LOCAL_NIM_DEPLOYMENT.md) - 📚 Chi tiết đầy đủ

**Tóm tắt nhanh:**

1. **Trên Workstation:** Start NIM với ports từ `nims.yaml`:
   - LLM: `-p 0.0.0.0:8999:8000` (port 8999)
   - Embedding: `-p 0.0.0.0:9080:8000` (port 9080)
   - Reranker: `-p 0.0.0.0:1976:8000` (port 1976)
2. **Trên Laptop:** Set environment variables với đúng ports:
   ```bash
   export LLM_SERVERURL="http://WORKSTATION_IP:8999/v1"
   export APP_EMBEDDINGS_SERVERURL="http://WORKSTATION_IP:9080/v1"
   export APP_RANKING_SERVERURL="http://WORKSTATION_IP:1976/v1"
   ```
3. **Test:** 
   ```bash
   curl http://WORKSTATION_IP:8999/v1/health/ready  # LLM
   curl http://WORKSTATION_IP:9080/v1/health/ready  # Embedding
   curl http://WORKSTATION_IP:1976/v1/health/ready  # Reranker
   ```

## 📚 Next Steps

- [README.md](README.md) - Full documentation
- [QUICK_START.md](QUICK_START.md) - Quick examples
- [REMOTE_NIM_QUICKSTART.md](REMOTE_NIM_QUICKSTART.md) - Remote NIM quick start
- [LOCAL_NIM_DEPLOYMENT.md](LOCAL_NIM_DEPLOYMENT.md) - Local NIM deployment guide
- [example_config.yaml](example_config.yaml) - Configuration examples

