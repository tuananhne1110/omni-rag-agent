# RAG Pipeline Flowchart

Tài liệu này mô tả chi tiết luồng xử lý của RAG pipeline hiện tại trong extension.

## Tổng Quan

RAG pipeline có 2 luồng chính:
1. **Document Ingestion Pipeline**: Upload và xử lý documents vào vector database
2. **RAG Search/QA Pipeline**: Tìm kiếm và trả lời câu hỏi dựa trên documents

---

## 1. Document Ingestion Pipeline

### Flowchart

```mermaid
flowchart TD
    Start([User Upload Documents]) --> Validate{Validate Input}
    Validate -->|Invalid| Error1[Return Error]
    Validate -->|Valid| CheckCollection{Collection Exists?}
    
    CheckCollection -->|No| Error2[Error: Collection not found]
    CheckCollection -->|Yes| Blocking{Blocking Mode?}
    
    Blocking -->|No| BackgroundTask[Submit Background Task]
    BackgroundTask --> TaskID[Return Task ID]
    
    Blocking -->|Yes| Ingest[Start Ingestion]
    
    Ingest --> NVIngest{Use NV-Ingest?}
    NVIngest -->|Yes| NVExtract[NV-Ingest Extraction]
    NVIngest -->|No| BasicExtract[Basic File Extraction]
    
    NVExtract --> ExtractText[Extract Text]
    ExtractText --> ExtractTables[Extract Tables]
    ExtractTables --> ExtractCharts[Extract Charts]
    ExtractCharts --> ExtractImages{Extract Images?}
    
    ExtractImages -->|Yes| ImageCaption[Image Captioning with VLM]
    ExtractImages -->|No| TextSplit
    
    ImageCaption --> TextSplit[Text Splitting/Chunking]
    BasicExtract --> TextSplit
    
    TextSplit --> ChunkSize[Apply chunk_size & chunk_overlap]
    ChunkSize --> Embedding[Generate Embeddings]
    
    Embedding --> ValidateMetadata{Has Custom Metadata?}
    ValidateMetadata -->|Yes| ValidateSchema[Validate Metadata Schema]
    ValidateMetadata -->|No| StoreVDB
    
    ValidateSchema -->|Valid| StoreVDB[Store to Vector DB]
    ValidateSchema -->|Invalid| MetadataError[Metadata Validation Error]
    
    StoreVDB --> BulkUpload[Bulk Upload to VDB]
    BulkUpload --> GenerateSummary{Generate Summary?}
    
    GenerateSummary -->|Yes| SummaryLLM[Generate Summary with LLM]
    SummaryLLM --> StoreMinIO[Store Summary to MinIO]
    StoreMinIO --> Success
    
    GenerateSummary -->|No| Success[Return Success Response]
    
    Success --> End([End])
    Error1 --> End
    Error2 --> End
    MetadataError --> End
    TaskID --> End
```

### Chi Tiết Các Bước

1. **Input Validation**
   - Validate file paths
   - Check collection exists
   - Validate custom metadata schema

2. **Document Extraction**
   - **NV-Ingest Mode**: Advanced extraction với tables, charts, images
   - **Basic Mode**: Simple text extraction

3. **Text Processing**
   - Text splitting với tokenizer
   - Apply chunk_size và chunk_overlap
   - Image captioning (nếu enable)

4. **Embedding Generation**
   - Generate embeddings cho mỗi chunk
   - Sử dụng embedding model (NVIDIA NIM hoặc local)

5. **Vector DB Storage**
   - Bulk upload chunks vào vector database
   - Store metadata cùng với vectors

6. **Summary Generation** (Optional)
   - Generate document summary với LLM
   - Store summary vào MinIO

---

## 2. RAG Search/QA Pipeline

### Flowchart - Full RAG Chain

```mermaid
flowchart TD
    Start([User Query]) --> RAGSearchTool[RAGSearchTool._run]
    RAGSearchTool --> Mode{search_only?}
    
    Mode -->|Yes| SearchOnly[Search Only Path]
    Mode -->|No| GenerateAnswer[Generate Answer Path]
    
    %% Search Only Path
    SearchOnly --> NvidiaRAGSearch[NvidiaRAG.search]
    NvidiaRAGSearch --> SearchPipeline[Search Pipeline]
    SearchPipeline --> FormatSearch[Format Search Results]
    FormatSearch --> ReturnSearch[Return Documents]
    
    %% Generate Answer Path
    GenerateAnswer --> NvidiaRAGGenerate[NvidiaRAG.generate]
    NvidiaRAGGenerate --> UseKB{use_knowledge_base?}
    
    UseKB -->|No| LLMOnly[LLM Chain Only]
    LLMOnly --> DirectAnswer[Generate Direct Answer]
    DirectAnswer --> ReturnAnswer
    
    UseKB -->|Yes| RAGChain[RAG Chain]
    
    %% RAG Chain Processing
    RAGChain --> ValidateInput[Validate Input & Collections]
    ValidateInput --> PrepareVDB[Prepare VDB Operator]
    PrepareVDB --> ProcessQuery[Process Query]
    
    ProcessQuery --> QueryRewrite{enable_query_rewriting?}
    QueryRewrite -->|Yes| RewriteQuery[Rewrite Query with LLM]
    QueryRewrite -->|No| CombineHistory[Combine with Chat History]
    
    RewriteQuery --> FilterGen{enable_filter_generator?}
    CombineHistory --> FilterGen
    
    FilterGen -->|Yes| GenerateFilter[Generate Filter Expression from NL]
    FilterGen -->|No| ValidateFilter{Has filter_expr?}
    
    GenerateFilter --> ProcessFilter[Process Filter Expression]
    ValidateFilter -->|Yes| ProcessFilter
    ValidateFilter -->|No| QueryDecomp
    
    ProcessFilter --> QueryDecomp{enable_query_decomposition?}
    
    QueryDecomp -->|Yes| IterativeDecomp[Iterative Query Decomposition]
    IterativeDecomp --> SubQueries[Generate Sub-queries]
    SubQueries --> ProcessSubQueries[Process Each Sub-query]
    ProcessSubQueries --> MergeContexts[Merge Contexts]
    MergeContexts --> FinalAnswer
    
    QueryDecomp -->|No| Reflection{ENABLE_REFLECTION?}
    
    Reflection -->|Yes| CheckRelevance[Check Context Relevance]
    CheckRelevance --> IsRelevant{Is Relevant?}
    IsRelevant -->|No| RetryQuery[Retry with Improved Query]
    RetryQuery --> CheckRelevance
    IsRelevant -->|Yes| RetrieveDocs
    
    Reflection -->|No| RetrieveDocs[Retrieve Documents]
    
    %% Document Retrieval
    RetrieveDocs --> ParallelRetrieval[Parallel Retrieval from Collections]
    ParallelRetrieval --> EmbedQuery[Embed Query]
    EmbedQuery --> VectorSearch[Vector Search in VDB]
    VectorSearch --> ApplyFilter[Apply Filter Expression]
    ApplyFilter --> TopK[Get Top K Documents]
    TopK --> Reranker{enable_reranker?}
    
    Reranker -->|Yes| RerankDocs[Rerank Documents]
    RerankDocs --> NormalizeScores[Normalize Relevance Scores]
    NormalizeScores --> ConfidenceFilter{confidence_threshold > 0?}
    
    ConfidenceFilter -->|Yes| FilterByScore[Filter by Confidence Score]
    ConfidenceFilter -->|No| VLMInference
    
    FilterByScore --> VLMInference{enable_vlm_inference?}
    Reranker -->|No| VLMInference
    
    VLMInference -->|Yes| AnalyzeImages[Analyze Images in Context]
    AnalyzeImages --> VLMResponse[Get VLM Response]
    VLMResponse --> BuildPrompt
    
    VLMInference -->|No| BuildPrompt[Build LLM Prompt]
    
    %% Answer Generation
    BuildPrompt --> AddContext[Add Retrieved Context]
    AddContext --> AddHistory[Add Chat History]
    AddHistory --> Guardrails{enable_guardrails?}
    
    Guardrails -->|Yes| CheckSafety[Check Query/Response Safety]
    CheckSafety --> Safe{Safe?}
    Safe -->|No| BlockResponse[Block Response]
    Safe -->|Yes| GenerateLLM
    
    Guardrails -->|No| GenerateLLM[Generate Answer with LLM]
    
    GenerateLLM --> StreamResponse[Stream Response]
    StreamResponse --> FormatCitations{enable_citations?}
    
    FormatCitations -->|Yes| PrepareCitations[Prepare Citations]
    PrepareCitations --> FormatResponse[Format Response with Citations]
    
    FormatCitations -->|No| FormatResponse
    
    FormatResponse --> ReturnAnswer[Return Answer]
    ReturnAnswer --> End([End])
    
    DirectAnswer --> ReturnAnswer
    ReturnSearch --> End
    BlockResponse --> End
    FinalAnswer --> ReturnAnswer
```

### Chi Tiết Các Bước

#### A. Query Processing Phase

1. **Query Rewriting** (Optional)
   - Input: Original query + chat history
   - Process: LLM rewrites query để standalone và context-aware
   - Output: Improved query for retrieval

2. **Filter Generation** (Optional)
   - Input: Natural language query + metadata schema
   - Process: LLM generates filter expression từ natural language
   - Output: Filter expression (e.g., `category == "advanced"`)

3. **Query Decomposition** (Optional)
   - Input: Complex query
   - Process: Decompose thành sub-queries, process từng sub-query
   - Output: Merged contexts từ tất cả sub-queries

#### B. Document Retrieval Phase

1. **Vector Search**
   - Embed query với embedding model
   - Search trong vector database (Milvus/Elasticsearch)
   - Apply filter expression nếu có
   - Retrieve top K documents (vdb_top_k)

2. **Reranking** (Optional)
   - Input: Top K documents từ vector search
   - Process: Rerank với reranker model
   - Output: Top reranker_top_k documents với relevance scores

3. **Confidence Filtering** (Optional)
   - Filter documents với score >= confidence_threshold
   - Normalize scores về range 0-1

4. **VLM Inference** (Optional)
   - Analyze images trong retrieved documents
   - Generate image captions/descriptions
   - Add VLM insights vào context

#### C. Answer Generation Phase

1. **Prompt Building**
   - Combine: System message + Chat history + Retrieved context + User query
   - Add VLM insights nếu có

2. **Guardrails** (Optional)
   - Check query safety
   - Check response safety
   - Block unsafe content

3. **LLM Generation**
   - Generate answer với LLM
   - Stream response real-time
   - Apply temperature, top_p, max_tokens

4. **Citation Formatting** (Optional)
   - Extract source documents
   - Format citations
   - Attach to response

---

## 3. Component Interactions

### Architecture Diagram

```mermaid
graph TB
    subgraph "User Interface"
        UI[Chat Interface]
        RAGWindow[RAG Manager Window]
    end
    
    subgraph "LC Agent Layer"
        RAGSearchTool[RAGSearchTool]
        RAGIngestorTool[RAGIngestorTool]
        RAGNetworkNode[RAGNetworkNode]
        RAGChatAgent[RAGChatAgent]
    end
    
    subgraph "NVIDIA RAG Core"
        NvidiaRAG[NvidiaRAG]
        RAGChain[RAG Chain]
        LLMChain[LLM Chain]
    end
    
    subgraph "Processing Services"
        Embedding[Embedding Model]
        Reranker[Reranker Model]
        LLM[LLM Model]
        VLM[VLM Model]
    end
    
    subgraph "Storage"
        VDB[(Vector Database<br/>Milvus/Elasticsearch)]
        MinIO[(MinIO<br/>Object Storage)]
    end
    
    subgraph "Document Processing"
        NVIngest[NV-Ingest Service]
        TextSplitter[Text Splitter]
    end
    
    UI --> RAGSearchTool
    UI --> RAGIngestorTool
    UI --> RAGChatAgent
    RAGWindow --> RAGIngestorTool
    
    RAGSearchTool --> NvidiaRAG
    RAGIngestorTool --> NvidiaRAG
    RAGNetworkNode --> NvidiaRAG
    RAGChatAgent --> NvidiaRAG
    
    NvidiaRAG --> RAGChain
    NvidiaRAG --> LLMChain
    
    RAGChain --> Embedding
    RAGChain --> Reranker
    RAGChain --> LLM
    RAGChain --> VLM
    RAGChain --> VDB
    
    LLMChain --> LLM
    
    RAGIngestorTool --> NVIngest
    NVIngest --> TextSplitter
    TextSplitter --> Embedding
    Embedding --> VDB
    VDB --> MinIO
```

---

## 4. Feature Flags & Configuration

### Query Processing Features

| Feature | Flag | Description |
|---------|------|-------------|
| Query Rewriting | `enable_query_rewriting` | Rewrite query based on chat history |
| Filter Generator | `enable_filter_generator` | Generate filter expressions from NL |
| Query Decomposition | `enable_query_decomposition` | Decompose complex queries into sub-queries |
| Reflection | `ENABLE_REFLECTION` | Check context relevance and retry if needed |

### Retrieval Features

| Feature | Flag | Description |
|---------|------|-------------|
| Reranker | `enable_reranker` | Rerank retrieved documents |
| Confidence Threshold | `confidence_threshold` | Filter documents by relevance score |
| VLM Inference | `enable_vlm_inference` | Analyze images in documents |

### Generation Features

| Feature | Flag | Description |
|---------|------|-------------|
| Citations | `enable_citations` | Include source citations in response |
| Guardrails | `enable_guardrails` | Check query/response safety |

---

## 5. Data Flow

### Search Only Flow

```
User Query
  ↓
RAGSearchTool._search_documents()
  ↓
NvidiaRAG.search()
  ↓
Query Processing (rewriting, filter generation)
  ↓
Vector Search (embedding + VDB query)
  ↓
Reranking (optional)
  ↓
Format Results
  ↓
Return Documents List
```

### QA Flow

```
User Query + Messages
  ↓
RAGSearchTool._generate_answer()
  ↓
NvidiaRAG.generate(use_knowledge_base=True)
  ↓
RAG Chain:
  ├─ Query Processing
  ├─ Document Retrieval
  ├─ Context Building
  └─ Answer Generation
  ↓
Stream Response + Citations
  ↓
Format & Return
```

### Ingestion Flow

```
File Paths
  ↓
RAGIngestorTool._upload_documents()
  ↓
NvidiaRAGIngestor.upload_documents()
  ↓
Document Extraction (NV-Ingest or Basic)
  ↓
Text Splitting/Chunking
  ↓
Embedding Generation
  ↓
Vector DB Storage
  ↓
Summary Generation (optional)
  ↓
Return Success
```

---

## 6. Error Handling

### Common Error Points

1. **Collection Not Found**
   - Check: Collection exists before retrieval/ingestion
   - Action: Return error or create collection

2. **Filter Expression Invalid**
   - Check: Validate against metadata schema
   - Action: Return validation error with details

3. **Model Service Unavailable**
   - Check: Health check before calling
   - Action: Return service unavailable error

4. **Document Extraction Failed**
   - Check: File format support
   - Action: Log error, continue with other documents

5. **Vector DB Connection Error**
   - Check: Connection health
   - Action: Retry or return connection error

---

## 7. Performance Considerations

### Parallel Processing

- **Multi-collection Retrieval**: Parallel retrieval từ nhiều collections
- **Filter Processing**: Parallel filter generation cho mỗi collection
- **Document Ingestion**: Batch processing với bulk upload

### Caching

- **Embedding Model**: LRU cache cho embedding model instances
- **LLM Model**: Cached model instances
- **Metadata Schemas**: Cached schema lookups

### Optimization

- **Top-K Strategy**: 
  - `vdb_top_k`: Large (40-100) for initial retrieval
  - `reranker_top_k`: Small (10-25) after reranking
- **Streaming**: Stream responses để reduce latency
- **Batch Operations**: Bulk uploads cho ingestion

---

## 8. Integration Points

### Chat USD Integration

```
ChatUSDNetworkNode
  ↓
ChatUSDSupervisorNode
  ↓
RAGNetworkNode (via route_nodes)
  ↓
RAGGenNode
  ↓
RAGModifier (processes @RAGSearch@ commands)
  ↓
RAGSearchTool / RAGIngestorTool
```

### Standalone RAG Agent

```
RAGChatAgent
  ↓
RAGChatNode
  ↓
RAGSearchTool (direct tool calling)
  ↓
NvidiaRAG.generate()
```

---

## 9. Example Flows

### Example 1: Simple Search

```
User: "Find documents about USD composition"
  ↓
RAGSearchTool._search_documents(query="USD composition")
  ↓
NvidiaRAG.search(query="USD composition")
  ↓
Embed query → Vector search → Rerank → Return top 10
  ↓
Format: "1. USD_Layers.pdf (score=0.95)\n2. Composition_Guide.pdf (score=0.89)..."
```

### Example 2: Complex QA with All Features

```
User: "What is the difference between USD layers and stages?"
  ↓
RAGSearchTool._generate_answer(query="...", enable_query_rewriting=True, enable_reranker=True)
  ↓
Query Rewriting: "Explain the distinction between USD layers and USD stages"
  ↓
Vector Search: Retrieve 40 documents
  ↓
Reranking: Top 10 most relevant
  ↓
LLM Generation: "USD layers are... USD stages are... The key difference is..."
  ↓
Citations: "Sources:\n1. USD_Layers.pdf\n2. Stages_Guide.pdf"
```

### Example 3: Document Upload

```
User: Upload "tutorial.pdf" to "usd_docs" collection
  ↓
RAGIngestorTool._upload_documents(filepaths=["tutorial.pdf"], collection_name="usd_docs")
  ↓
NV-Ingest: Extract text, tables, charts
  ↓
Text Split: 15 chunks (chunk_size=1024, overlap=150)
  ↓
Embeddings: 15 vectors (dimension=2048)
  ↓
Vector DB: Store 15 chunks + metadata
  ↓
Summary: Generate summary → Store to MinIO
  ↓
Return: "Successfully uploaded tutorial.pdf (15 chunks)"
```

---

## 10. Configuration Reference

### Key Parameters

```yaml
# Retrieval
vdb_top_k: 40              # Initial retrieval from VDB
reranker_top_k: 10         # Final documents after reranking
confidence_threshold: 0.0  # Minimum relevance score

# Generation
temperature: 0.0           # LLM temperature
top_p: 1.0                 # Top-p sampling
max_tokens: 4096           # Max tokens to generate

# Ingestion
chunk_size: 1024           # Chunk size for splitting
chunk_overlap: 150         # Overlap between chunks

# Features
enable_reranker: true
enable_citations: true
enable_query_rewriting: false
enable_filter_generator: false
enable_query_decomposition: false
enable_vlm_inference: false
enable_guardrails: false
```

---

## Kết Luận

RAG pipeline hiện tại là một hệ thống phức tạp với nhiều tính năng nâng cao:

✅ **Document Ingestion**: Hỗ trợ nhiều format, NV-Ingest integration, metadata validation
✅ **Advanced Retrieval**: Query rewriting, filter generation, reranking, VLM inference
✅ **Smart Generation**: Query decomposition, reflection, guardrails, citations
✅ **Multi-collection Support**: Parallel retrieval từ nhiều collections
✅ **Flexible Configuration**: Nhiều feature flags để customize behavior

Pipeline được thiết kế để:
- **Scalable**: Parallel processing, batch operations
- **Flexible**: Feature flags, optional components
- **Robust**: Error handling, validation, health checks
- **User-friendly**: Simple API, automatic formatting

