# 🖥️ Local NIM Deployment Guide

Hướng dẫn deploy NVIDIA NIM models trên workstation riêng và config extension trên laptop để gọi API đến đó.

## 📋 Tổng Quan

Thay vì dùng **NVIDIA API Catalog** (cloud-based), bạn có thể:
- ✅ Deploy NIM models trên workstation/server riêng (có GPU)
- ✅ Chạy Isaac Sim trên laptop riêng (không cần GPU mạnh)
- ✅ Full control, lower latency
- ✅ Không cần internet (sau khi download models)
- ✅ Tùy chỉnh resources (GPU, memory)

## 🏗️ Architecture

```
┌─────────────────────┐         Network          ┌─────────────────────┐
│                     │                          │                     │
│   Laptop (Isaac     │  ──────── API ────────>  │  Workstation (NIM   │
│    Sim + Extension) │  <────── Response ─────  │   Models + GPU)     │
│                     │                          │                     │
│  - Isaac Sim        │                          │  - NIM LLM          │
│  - Kit USD Agents   │                          │  - NIM Embedding    │
│  - RAG Extension    │                          │  - NIM Reranker     │
│                     │                          │  - Vector DB        │
└─────────────────────┘                          └─────────────────────┘
```

**Workflow:**
1. Isaac Sim chạy trên laptop
2. Extension gọi API đến NIM endpoints trên workstation
3. Workstation xử lý models và trả về kết quả

## 🚀 Bước 1: Deploy NIM Models trên Workstation

### 1.1. Cài đặt NVIDIA NIM

```bash
# Install NVIDIA NIM CLI
pip install nim

# Hoặc dùng Docker
docker pull nvcr.io/nim/nim:latest
```

### 1.2. Start NIM Models

#### **LLM Model** (Text Generation)

```bash
# Start LLM NIM container (port 8999 external)
docker run --gpus all -d \
  --name nim-llm \
  -p 8999:8000 \
  -e NVIDIA_API_KEY="nvapi-..." \
  -e NIM_HOST="0.0.0.0" \
  nvcr.io/nim/nvidia/llama-3.3-nemotron-super-49b-v1.5:1.13.1

# Hoặc dùng nim CLI
nim start nvidia/llama-3.3-nemotron-super-49b-v1.5 \
  --port 8999 \
  --api-key "nvapi-..."
```

**Endpoint:** `http://localhost:8999/v1` (hoặc `http://WORKSTATION_IP:8999/v1` từ laptop)

#### **Embedding Model**

```bash
# Start Embedding NIM container (port 9080 external)
docker run --gpus all -d \
  --name nemoretriever-embedding-ms \
  -p 9080:8000 \
  -e NVIDIA_API_KEY="nvapi-..." \
  -e NIM_HOST="0.0.0.0" \
  nvcr.io/nim/nvidia/llama-3.2-nv-embedqa-1b-v2:1.10.0

# Hoặc dùng nim CLI
nim start nvidia/llama-3.2-nv-embedqa-1b-v2 \
  --port 9080 \
  --api-key "nvapi-..."
```

**Endpoint:** `http://localhost:9080/v1` (hoặc `http://WORKSTATION_IP:9080/v1` từ laptop)

#### **Reranker Model**

```bash
# Start Reranker NIM container (port 1976 external)
docker run --gpus all -d \
  --name nemoretriever-ranking-ms \
  -p 1976:8000 \
  -e NVIDIA_API_KEY="nvapi-..." \
  -e NIM_HOST="0.0.0.0" \
  nvcr.io/nim/nvidia/llama-3.2-nv-rerankqa-1b-v2:1.8.0

# Hoặc dùng nim CLI
nim start nvidia/llama-3.2-nv-rerankqa-1b-v2 \
  --port 1976 \
  --api-key "nvapi-..."
```

**Endpoint:** `http://localhost:1976/v1` (hoặc `http://WORKSTATION_IP:1976/v1` từ laptop)

#### **VLM Model** (Optional, cho image understanding)

```bash
# Start VLM NIM container (port 1977 external)
docker run --gpus all -d \
  --name nemo-vlm-microservice \
  -p 1977:8000 \
  -e NVIDIA_API_KEY="nvapi-..." \
  -e NIM_HOST="0.0.0.0" \
  nvcr.io/nim/nvidia/llama-3.1-nemotron-nano-vl-8b-v1:1.3.1

# Hoặc dùng nim CLI
nim start nvidia/llama-3.1-nemotron-nano-vl-8b-v1 \
  --port 1977 \
  --api-key "nvapi-..."
```

**Endpoint:** `http://localhost:1977/v1` (hoặc `http://WORKSTATION_IP:1977/v1` từ laptop)

### 1.3. Verify NIM Endpoints

```bash
# Test LLM endpoint (port 8999)
curl http://localhost:8999/v1/health/ready

# Test Embedding endpoint (port 9080)
curl http://localhost:9080/v1/health/ready

# Test Reranker endpoint (port 1976)
curl http://localhost:1976/v1/health/ready

# Test VLM endpoint (port 1977, optional)
curl http://localhost:1977/v1/health/ready
```

## ⚙️ Bước 2: Expose NIM Endpoints từ Workstation

### 2.1. Expose Ports (Trên Workstation)

**Option A: Bind to All Interfaces (Recommended cho LAN)**

```bash
# Start NIM với bind address 0.0.0.0 (accessible từ network)
# LLM (port 8999)
docker run --gpus all -d \
  --name nim-llm-ms \
  -p 0.0.0.0:8999:8000 \  # Bind to all interfaces
  -e NVIDIA_API_KEY="nvapi-..." \
  -e NIM_HOST="0.0.0.0" \
  nvcr.io/nim/nvidia/llama-3.3-nemotron-super-49b-v1.5:1.13.1

# Embedding (port 9080)
docker run --gpus all -d \
  --name nemoretriever-embedding-ms \
  -p 0.0.0.0:9080:8000 \
  -e NVIDIA_API_KEY="nvapi-..." \
  -e NIM_HOST="0.0.0.0" \
  nvcr.io/nim/nvidia/llama-3.2-nv-embedqa-1b-v2:1.10.0

# Reranker (port 1976)
docker run --gpus all -d \
  --name nemoretriever-ranking-ms \
  -p 0.0.0.0:1976:8000 \
  -e NVIDIA_API_KEY="nvapi-..." \
  -e NIM_HOST="0.0.0.0" \
  nvcr.io/nim/nvidia/llama-3.2-nv-rerankqa-1b-v2:1.8.0

# VLM (port 1977, optional)
docker run --gpus all -d \
  --name nemo-vlm-microservice \
  -p 0.0.0.0:1977:8000 \
  -e NVIDIA_API_KEY="nvapi-..." \
  -e NIM_HOST="0.0.0.0" \
  nvcr.io/nim/nvidia/llama-3.1-nemotron-nano-vl-8b-v1:1.3.1
```

**Option B: SSH Tunnel (Secure, cho remote access)**

Trên laptop, tạo SSH tunnel:

```bash
# SSH tunnel từ laptop đến workstation
ssh -L 8999:localhost:8999 user@workstation-ip  # LLM
ssh -L 9080:localhost:9080 user@workstation-ip  # Embedding
ssh -L 1976:localhost:1976 user@workstation-ip  # Reranker
ssh -L 1977:localhost:1977 user@workstation-ip  # VLM (optional)

# Sau đó trên laptop dùng localhost như local NIM
```

**Option C: Firewall Rules (Cho production)**

```bash
# Trên workstation, allow incoming connections
sudo ufw allow 8999/tcp  # LLM
sudo ufw allow 9080/tcp  # Embedding
sudo ufw allow 1976/tcp  # Reranker
sudo ufw allow 1977/tcp  # VLM (optional)
```

### 2.2. Get Workstation IP Address

```bash
# Trên workstation, lấy IP address
# Linux/Mac
hostname -I
# hoặc
ip addr show

# Windows
ipconfig
```

**Lưu ý:** Đảm bảo laptop và workstation cùng network (LAN) hoặc có thể reach được qua internet.

## ⚙️ Bước 3: Config Extension trên Laptop

### 3.1. Environment Variables (Trên Laptop)

**Thay `WORKSTATION_IP` bằng IP thực của workstation:**

```bash
# LLM endpoint (remote NIM trên workstation - port 8999)
export LLM_SERVERURL="http://WORKSTATION_IP:8999/v1"

# Embedding endpoint (remote NIM trên workstation - port 9080)
export APP_EMBEDDINGS_SERVERURL="http://WORKSTATION_IP:9080/v1"

# Reranker endpoint (remote NIM trên workstation - port 1976)
export APP_RANKING_SERVERURL="http://WORKSTATION_IP:1976/v1"

# VLM endpoint (optional - port 1977)
export APP_VLM_SERVERURL="http://WORKSTATION_IP:1977/v1"

# Vector Database (có thể trên workstation hoặc laptop)
export APP_VECTORSTORE_URL="http://WORKSTATION_IP:19530"  # Nếu VDB trên workstation
# hoặc
export APP_VECTORSTORE_URL="http://localhost:19530"  # Nếu VDB trên laptop

export COLLECTION_NAME="knowledge_base"
```

**Example với IP cụ thể:**

```bash
# Nếu workstation IP là 192.168.1.100
export LLM_SERVERURL="http://192.168.1.100:8999/v1"
export APP_EMBEDDINGS_SERVERURL="http://192.168.1.100:9080/v1"
export APP_RANKING_SERVERURL="http://192.168.1.100:1976/v1"
export APP_VLM_SERVERURL="http://192.168.1.100:1977/v1"  # Optional
```

### 3.2. Config File (YAML/JSON) - Trên Laptop

Tạo file `nvidia_rag_config.yaml` trên laptop:

```yaml
# LLM Configuration (Remote NIM trên workstation)
llm:
  model_name: "nvidia/llama-3.3-nemotron-super-49b-v1.5"
  server_url: "http://WORKSTATION_IP:8999/v1"  # Remote NIM endpoint (port 8999)
  model_engine: "nvidia-ai-endpoints"
  parameters:
    max_tokens: 32768
    temperature: 0
    top_p: 1.0

# Embedding Configuration (Remote NIM trên workstation)
embeddings:
  model_name: "nvidia/llama-3.2-nv-embedqa-1b-v2"
  server_url: "http://WORKSTATION_IP:9080/v1"  # Remote NIM endpoint (port 9080)
  model_engine: "nvidia-ai-endpoints"
  dimensions: 2048

# Reranker Configuration (Remote NIM trên workstation)
ranking:
  model_name: "nvidia/llama-3.2-nv-rerankqa-1b-v2"
  server_url: "http://WORKSTATION_IP:1976/v1"  # Remote NIM endpoint (port 1976)
  model_engine: "nvidia-ai-endpoints"
  enable_reranker: true

# VLM Configuration (Optional, Remote NIM trên workstation)
vlm:
  model_name: "nvidia/llama-3.1-nemotron-nano-vl-8b-v1"
  server_url: "http://WORKSTATION_IP:1977/v1"  # Remote NIM endpoint (port 1977)

# Vector Database
# Option 1: VDB trên workstation
vector_store:
  name: "milvus"
  url: "http://WORKSTATION_IP:19530"  # Remote VDB
  default_collection_name: "knowledge_base"

# Option 2: VDB trên laptop (nếu bạn chạy Milvus local)
# vector_store:
#   name: "milvus"
#   url: "http://localhost:19530"
#   default_collection_name: "knowledge_base"
```

**Example với IP cụ thể (192.168.1.100):**

```yaml
llm:
  server_url: "http://192.168.1.100:8999/v1"  # Port 8999

embeddings:
  server_url: "http://192.168.1.100:9080/v1"  # Port 9080

ranking:
  server_url: "http://192.168.1.100:1976/v1"  # Port 1976

vlm:
  server_url: "http://192.168.1.100:1977/v1"  # Port 1977 (optional)

vector_store:
  url: "http://192.168.1.100:19530"  # Nếu VDB trên workstation
```

### 3.3. Load Config trong Code (Trên Laptop)

```python
import os
from nvidia_rag.utils.common import get_config

# Set config file path
os.environ["NVIDIA_RAG_CONFIG_PATH"] = "/path/to/nvidia_rag_config.yaml"

# Hoặc set từ dict (với workstation IP)
config = get_config()
WORKSTATION_IP = "192.168.1.100"  # Thay bằng IP thực của workstation

config.llm.server_url = f"http://{WORKSTATION_IP}:8999/v1"  # Port 8999
config.embeddings.server_url = f"http://{WORKSTATION_IP}:9080/v1"  # Port 9080
config.ranking.server_url = f"http://{WORKSTATION_IP}:1976/v1"  # Port 1976
```

## 🔧 Bước 4: Config Extension trong Kit USD Agents (Trên Laptop)

### 4.1. AgentIQ Config (Trên Laptop)

Trong AgentIQ UI trên laptop, set các endpoints đến workstation:

```yaml
RAG_Agent:
  # Remote NIM endpoints (trên workstation)
  llm_endpoint: "http://WORKSTATION_IP:8999/v1"  # Port 8999
  embedding_endpoint: "http://WORKSTATION_IP:9080/v1"  # Port 9080
  reranker_endpoint: "http://WORKSTATION_IP:1976/v1"  # Port 1976
  vlm_endpoint: "http://WORKSTATION_IP:1977/v1"  # Port 1977 (optional)
  
  # Vector Database (có thể trên workstation hoặc laptop)
  vdb_endpoint: "http://WORKSTATION_IP:19530"  # Nếu VDB trên workstation
  # hoặc
  # vdb_endpoint: "http://localhost:19530"  # Nếu VDB trên laptop
  
  default_collection: "knowledge_base"
  enable_reranker: true
  enable_citations: true
```

**Example với IP cụ thể:**

```yaml
RAG_Agent:
  llm_endpoint: "http://192.168.1.100:8999/v1"
  embedding_endpoint: "http://192.168.1.100:9080/v1"
  reranker_endpoint: "http://192.168.1.100:1976/v1"
  vlm_endpoint: "http://192.168.1.100:1977/v1"  # Optional
  vdb_endpoint: "http://192.168.1.100:19530"
```

### 4.2. Programmatic Config (Trên Laptop)

```python
from omni.ai.langchain.agent.rag import RAGSearchTool

# Initialize với remote NIM endpoints
search_tool = RAGSearchTool()

# Config sẽ tự động load từ nvidia_rag config system
# Hoặc override trong code:
from nvidia_rag.utils.common import get_config
config = get_config()
WORKSTATION_IP = "192.168.1.100"  # Thay bằng IP thực

config.llm.server_url = f"http://{WORKSTATION_IP}:8999/v1"  # Port 8999
config.embeddings.server_url = f"http://{WORKSTATION_IP}:9080/v1"  # Port 9080
config.ranking.server_url = f"http://{WORKSTATION_IP}:1976/v1"  # Port 1976
```

## 📊 Bước 5: Verify Setup

### 5.1. Test Network Connectivity (Từ Laptop)

```bash
# Test connectivity từ laptop đến workstation
# Thay WORKSTATION_IP bằng IP thực

# Test LLM endpoint (port 8999)
curl http://WORKSTATION_IP:8999/v1/health/ready

# Test Embedding endpoint (port 9080)
curl http://WORKSTATION_IP:9080/v1/health/ready

# Test Reranker endpoint (port 1976)
curl http://WORKSTATION_IP:1976/v1/health/ready

# Test VLM endpoint (port 1977, optional)
curl http://WORKSTATION_IP:1977/v1/health/ready

# Nếu dùng SSH tunnel, test localhost:
curl http://localhost:8999/v1/health/ready
```

### 5.2. Test Health Checks (Từ Laptop)

```python
from nvidia_rag.rag_server.main import NvidiaRAG

rag = NvidiaRAG()

# Check health với dependency checks
health = await rag.health(check_dependencies=True)
print(health)

# Should show:
# - LLM: healthy at http://WORKSTATION_IP:8999/v1
# - Embedding: healthy at http://WORKSTATION_IP:9080/v1
# - Reranker: healthy at http://WORKSTATION_IP:1976/v1
# - VLM: healthy at http://WORKSTATION_IP:1977/v1 (if enabled)
```

### 5.3. Test RAG Search (Từ Laptop)

```python
from omni.ai.langchain.agent.rag import RAGSearchTool

search = RAGSearchTool()

result = search.invoke({
    "query": "What is USD?",
    "collection_name": "knowledge_base"
})

print(result)  # Should work với remote NIM trên workstation
```

## 🐳 Docker Compose Example

Tạo `docker-compose.nim.yml`:

```yaml
version: '3.8'

services:
  nim-llm:
    image: nvcr.io/nim/nvidia/llama-3.3-nemotron-super-49b-v1.5:1.13.1
    container_name: nim-llm-ms
    ports:
      - "8999:8000"  # External port 8999
    environment:
      - NGC_API_KEY=${NGC_API_KEY}
      - NIM_HOST=0.0.0.0
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              device_ids: ['${LLM_MS_GPU_ID:-1}']
              capabilities: [gpu]

  nemoretriever-embedding-ms:
    image: nvcr.io/nim/nvidia/llama-3.2-nv-embedqa-1b-v2:1.10.0
    container_name: nemoretriever-embedding-ms
    ports:
      - "9080:8000"  # External port 9080
    environment:
      - NGC_API_KEY=${NGC_API_KEY}
      - NIM_HOST=0.0.0.0
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              device_ids: ['${EMBEDDING_MS_GPU_ID:-0}']
              capabilities: [gpu]

  nemoretriever-ranking-ms:
    image: nvcr.io/nim/nvidia/llama-3.2-nv-rerankqa-1b-v2:1.8.0
    container_name: nemoretriever-ranking-ms
    ports:
      - "1976:8000"  # External port 1976
    environment:
      - NGC_API_KEY=${NGC_API_KEY}
      - NIM_HOST=0.0.0.0
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              device_ids: ['${RANKING_MS_GPU_ID:-0}']
              capabilities: [gpu]

  nemo-vlm-microservice:
    image: nvcr.io/nim/nvidia/llama-3.1-nemotron-nano-vl-8b-v1:1.3.1
    container_name: nemo-vlm-microservice
    ports:
      - "1977:8000"  # External port 1977 (optional)
    environment:
      - NGC_API_KEY=${NGC_API_KEY}
      - NIM_HOST=0.0.0.0
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              device_ids: ['${VLM_MS_GPU_ID:-5}']
              capabilities: [gpu]
```

Start tất cả:

```bash
docker-compose -f docker-compose.nim.yml up -d
```

## ⚠️ Lưu Ý Quan Trọng

### Trên Workstation (NIM Models)

1. **GPU Requirements**: NIM models cần GPU. Đảm bảo workstation có GPU đủ mạnh.
2. **Memory**: Mỗi model cần ~10-50GB RAM tùy model size.
3. **Ports**: Đảm bảo ports (8999, 9080, 1976, 1977) không conflict với services khác.
   - **8999**: LLM model
   - **9080**: Embedding model
   - **1976**: Reranker model
   - **1977**: VLM model (optional)
4. **Firewall**: Mở ports để laptop có thể access:
   ```bash
   sudo ufw allow 8999/tcp  # LLM
   sudo ufw allow 9080/tcp  # Embedding
   sudo ufw allow 1976/tcp  # Reranker
   sudo ufw allow 1977/tcp  # VLM (optional)
   ```
5. **Network Binding**: Bind containers với `0.0.0.0` và set `NIM_HOST=0.0.0.0` để accessible từ network:
   ```bash
   -p 0.0.0.0:8999:8000  # Not just -p 8999:8000
   -e NIM_HOST=0.0.0.0
   ```

### Trên Laptop (Isaac Sim + Extension)

1. **Network**: Đảm bảo laptop và workstation cùng network (LAN) hoặc có thể reach được.
2. **Latency**: Network latency sẽ ảnh hưởng đến response time. LAN thường < 10ms.
3. **API Key**: Vẫn cần `NVIDIA_API_KEY` trên workstation để download models lần đầu.
4. **Vector DB**: Có thể chạy VDB trên workstation hoặc laptop tùy setup.
5. **Config**: Đảm bảo config trên laptop point đến đúng workstation IP.

### Network Setup

**Same LAN (Recommended):**
```
Laptop (192.168.1.50) <---> Router <---> Workstation (192.168.1.100)
```

**Different Networks (SSH Tunnel):**
```bash
# Trên laptop, tạo SSH tunnel
ssh -L 8999:localhost:8999 user@workstation-ip  # LLM
ssh -L 9080:localhost:9080 user@workstation-ip  # Embedding
ssh -L 1976:localhost:1976 user@workstation-ip  # Reranker
# Sau đó dùng localhost:8999, localhost:9080, localhost:1976 trên laptop
```

**Internet (Production):**
- Cần VPN hoặc secure tunnel
- Consider using reverse proxy (nginx) với SSL

## 🔄 Switching giữa API Catalog và Remote NIM

### Dùng API Catalog (default)

```yaml
llm:
  server_url: ""  # Empty = API Catalog
```

### Dùng Remote NIM trên Workstation

```yaml
llm:
  server_url: "http://WORKSTATION_IP:8999/v1"  # Remote endpoint (port 8999)

embeddings:
  server_url: "http://WORKSTATION_IP:9080/v1"  # Remote endpoint (port 9080)

ranking:
  server_url: "http://WORKSTATION_IP:1976/v1"  # Remote endpoint (port 1976)
```

Extension tự động detect và switch!

## 📝 Complete Example: Laptop + Workstation Setup

### Trên Workstation (192.168.1.100)

```bash
# 1. Start NIM models với network binding (dùng ports từ nims.yaml)
# LLM (port 8999)
docker run --gpus all -d \
  --name nim-llm-ms \
  -p 0.0.0.0:8999:8000 \
  -e NGC_API_KEY="nvapi-..." \
  -e NIM_HOST="0.0.0.0" \
  nvcr.io/nim/nvidia/llama-3.3-nemotron-super-49b-v1.5:1.13.1

# Embedding (port 9080)
docker run --gpus all -d \
  --name nemoretriever-embedding-ms \
  -p 0.0.0.0:9080:8000 \
  -e NGC_API_KEY="nvapi-..." \
  -e NIM_HOST="0.0.0.0" \
  nvcr.io/nim/nvidia/llama-3.2-nv-embedqa-1b-v2:1.10.0

# Reranker (port 1976)
docker run --gpus all -d \
  --name nemoretriever-ranking-ms \
  -p 0.0.0.0:1976:8000 \
  -e NGC_API_KEY="nvapi-..." \
  -e NIM_HOST="0.0.0.0" \
  nvcr.io/nim/nvidia/llama-3.2-nv-rerankqa-1b-v2:1.8.0

# 2. Start Vector DB (optional, có thể trên laptop)
docker run -d --name milvus \
  -p 0.0.0.0:19530:19530 \
  milvusdb/milvus:latest

# 3. Verify endpoints accessible
curl http://localhost:8999/v1/health/ready  # LLM
curl http://localhost:9080/v1/health/ready  # Embedding
curl http://localhost:1976/v1/health/ready  # Reranker
```

### Trên Laptop

```bash
# 1. Set environment variables (dùng ports từ nims.yaml)
export LLM_SERVERURL="http://192.168.1.100:8999/v1"  # Port 8999
export APP_EMBEDDINGS_SERVERURL="http://192.168.1.100:9080/v1"  # Port 9080
export APP_RANKING_SERVERURL="http://192.168.1.100:1976/v1"  # Port 1976
export APP_VLM_SERVERURL="http://192.168.1.100:1977/v1"  # Port 1977 (optional)
export APP_VECTORSTORE_URL="http://192.168.1.100:19530"

# 2. Test connectivity
curl http://192.168.1.100:8999/v1/health/ready  # LLM
curl http://192.168.1.100:9080/v1/health/ready  # Embedding
curl http://192.168.1.100:1976/v1/health/ready  # Reranker

# 3. Start Isaac Sim (extension sẽ tự động load config)
```

### Config File trên Laptop

`nvidia_rag_config.yaml`:

```yaml
llm:
  model_name: "nvidia/llama-3.3-nemotron-super-49b-v1.5"
  server_url: "http://192.168.1.100:8999/v1"  # Port 8999

embeddings:
  model_name: "nvidia/llama-3.2-nv-embedqa-1b-v2"
  server_url: "http://192.168.1.100:9080/v1"  # Port 9080

ranking:
  model_name: "nvidia/llama-3.2-nv-rerankqa-1b-v2"
  server_url: "http://192.168.1.100:1976/v1"  # Port 1976

vlm:
  model_name: "nvidia/llama-3.1-nemotron-nano-vl-8b-v1"
  server_url: "http://192.168.1.100:1977/v1"  # Port 1977 (optional)

vector_store:
  url: "http://192.168.1.100:19530"
  default_collection_name: "knowledge_base"
```

Set config path:

```bash
export NVIDIA_RAG_CONFIG_PATH="/path/to/nvidia_rag_config.yaml"
```

## 📚 Tài Liệu Tham Khảo

- [NVIDIA NIM Documentation](https://docs.nvidia.com/nim/)
- [NIM Docker Images](https://catalog.ngc.nvidia.com/orgs/nim)
- [nvidia_rag Configuration Guide](https://github.com/nvidia/nvidia-rag)

