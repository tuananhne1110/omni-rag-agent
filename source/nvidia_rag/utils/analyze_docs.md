# Phân tích các file trong utils

## 1. common.py - file tiện ích chung
**Mục đích**
*   FIle này cung cấp các hàm tiện ích dùng chung cho toàn bộ hệ thống RAG, bao gồm xử lý môi trường, cấu hình, metadata và filter expressions.

**Các thành phần chính**
*   **1.1 filter_documents_by_confidence()**
    *   Chức năng: Lọc các document dựa trên điểm tin cậy
    *   Cách hoạt động:
        *   Đọc điểm relevance_score từ metadata của mỗi document
        *   Xử lý an toàn các trường hợp None, giá trị không hợp lệ
        *   Chỉ giữ lại documents có điểm >= threshold
        Log số lượng documents trước/sau khi lọc

*   **1.2 get_env_variable()**
    *   Chức năng: Lấy biến môi trường với giá trị mặc định an toàn
    *   Cách hoạt động:
        *   Kiểm tra biến môi trường có tồn tại không
        *   Kiểm tra độ dài (0 < length <= 256 ký tự)
        *   Nếu không hợp lệ → dùng default_value
        *   Log cảnh báo khi dùng giá trị mặc định

*   **1.3 get_config()**
    *   Chức năng: Đọc và parse cấu hình ứng dụng
    *   Cách hoạt động:
        *   Đọc từ file được chỉ định trong APP_CONFIG_FILE
        *   Nếu không tìm thấy → raise RuntimeError
        *   Trả về object ConfigWizard chứa toàn bộ cấu hình
    
*   **1.4 combine_dicts()**
    *   **Chức năng:** Gộp 2 dictionaries một cách đệ quy
    *   **Cách hoạt động:**
        *   Bắt đầu với copy của dict_a
        *   Với mỗi key trong dict_b:
            *   Nếu cả 2 đều là dict → gộp đệ quy
            *   Ngược lại → giá trị từ dict_b ghi đè dict_a
        *   Thêm các key mới từ dict_b
    *   **Ứng dụng:** Merge cấu hình từ nhiều nguồn (file mặc định + file custom)

*   **1.5 sanitize_nim_url()**
    *   **Chức năng:** Chuẩn hóa URL cho NIM (NVIDIA Inference Microservice)
    *   **Cách hoạt động:**
        1. **Thêm protocol:** Nếu URL không có http(s):// → thêm "http://" và "/v1"
        2. **Đăng ký model:** Nếu URL là endpoint NVIDIA chính thức:
            - `integrate.api.nvidia.com`
            - `ai.api.nvidia.com`
            - `api.nvcf.nvidia.com`
            
            → Đăng ký model với client tương ứng:
            - embedding → NVIDIAEmbeddings
            - chat → ChatNVIDIA
            - ranking → NVIDIARerank
    *   **Ví dụ:**
        *   Input: "localhost:8000", "llama-3", "chat"
        *   Output: "http://localhost:8000/v1"

*   **1.6 get_metadata_configuration()**
    *   **Chức năng:** Chuẩn bị cấu hình metadata cho một collection
    *   **Cách hoạt động:**
        *   Tạo thư mục tạm cho metadata CSV
        *   Gọi prepare_custom_metadata_dataframe() để tạo DataFrame
        *   Trả về: csv_file_path, source_field_name, metadata_fields
    *   **Khi nào dùng:** Khi upload documents với custom metadata

*   **1.7 prepare_custom_metadata_dataframe()**
    *   **Chức năng:** Tạo DataFrame metadata và lưu thành CSV
    *   **Cách hoạt động:**
        1. **Xây dựng map:** filename → metadata
        2. **Thu thập tất cả fields:** Quét tất cả metadata để tìm các field unique
        3. **Tạo DataFrame:**
            - Mỗi row = 1 file
            - Mỗi column = 1 metadata field
            - Điền None cho các field không có giá trị
        4. **Xử lý giá trị rỗng:**
            - Empty list → None
            - None → None
            - Empty string → None
        5. **Lưu CSV:** Ghi DataFrame ra file
    *   **Ví dụ DataFrame:**
    ```
    | source           | filename    | author | tags        |
    |------------------|-------------|--------|-------------|
    | /path/file1.pdf  | file1.pdf   | Alice  | ['AI','ML'] |
    | /path/file2.pdf  | file2.pdf   | None   | ['Tech']    |
    ```

*   **1.8 validate_filter_expr()**
    *   **Chức năng:** Validate filter expression cho nhiều collections
    *   **Cách hoạt động phụ thuộc Vector Store:**
        1. **Elasticsearch:**
            *   Kiểm tra filter_expr là list of dicts
            *   Mỗi item phải là dictionary
            *   Không cần validate với schema (Elasticsearch tự xử lý)
        2. **Milvus:**
        *   Kiểm tra filter_expr là string
        *   Validate với metadata schema của từng collection (parallel)
        *   Có 2 modes:
            *   **Flexible mode (allow_partial_filtering=True):** Chấp nhận nếu ≥1 collection hỗ trợ filter
            *   **Strict mode (allow_partial_filtering=False):** Yêu cầu TẤT CẢ collections phải hỗ trợ
    *   **Kết quả trả về**
        ```
        {
            "status": True/False,
            "validated_collections": [...],  # Collections hỗ trợ filter
            "error_message": "...",          # Nếu có lỗi
            "details": [...]                 # Chi tiết lỗi từng collection
        }
        ```
        *   **Ví dụ Strict Mode:**
            ```
                Collections: ["docs", "images", "videos"]
                Filter: "content_metadata["year"] > 2020"

                - docs: có field "year" → OK
                - images: có field "year" → OK  
                - videos: KHÔNG có field "year" → FAIL

                → Strict mode: Trả về status=False (không phải tất cả đều support)
            ```

        *   **Ví dụ Flexible Mode:**
            ```
                Cùng trường hợp trên
                → Flexible mode: Trả về status=True, validated_collections=["docs", "images"]
            ```
*   **1.9 process_filter_expr()**
    *   **Chức năng:** Transform filter expression sang cú pháp phù hợp với vector store
    *   **Cách hoạt động:** 
        1. **Elasticsearch:**
            - Kiểm tra là list of dicts
            - Validate format
            - Trả về nguyên bản nếu hợp lệ
        2.  **Milvus:**
            - Kiểm tra là string
            - Cần metadata_schema_data để transform
            - Sử dụng `FilterExpressionParser`:
                - Parse filter expression
                - Validate semantics
                - Transform sang Milvus syntax
        3.  **Xử lý lỗi:**
            - Nếu `is_generated_filter=True` (từ LLM):
                - Log warning
                - Trả về "" (bỏ qua filter lỗi)
            - Nếu `is_generated_filter=False` (từ user):
                - Raise ValueError (yêu cầu user sửa)
    *   **Ví dụ Transform (Milvus):**
        ```
        Input:  content_metadata["date"] = "2024-01-15"
        Output: (content_metadata["date"] >= "2024-01-15T00:00:00Z" 
                and content_metadata["date"] <= "2024-01-15T23:59:59Z")

        Input:  content_metadata["tags"] includes "AI"
        Output: array_contains(content_metadata["tags"], "AI")
        ```
## 2. configuration.py - Định nghĩa cấu hình
**Mục đích**
*   Định nghĩa toàn bộ cấu trúc cấu hình cho hệ thống RAG, sử dụng decorator `@configclass` và `configfield`.

**Cấu trúc tổng thể**
*   File này định nghĩa các class cấu hình theo hierarchy:
    ```
    AppConfig (root)
    ├── vector_store: VectorStoreConfig
    ├── llm: LLMConfig
    │   └── parameters: ModelParametersConfig
    ├── query_rewriter: QueryRewriterConfig
    ├── filter_expression_generator: FilterExpressionGeneratorConfig
    ├── text_splitter: TextSplitterConfig
    ├── embeddings: EmbeddingConfig
    ├── ranking: RankingConfig
    ├── retriever: RetrieverConfig
    ├── nv_ingest: NvIngestConfig
    ├── tracing: TracingConfig
    ├── vlm: VLMConfig
    ├── minio: MinioConfig
    ├── summarizer: SummarizerConfig
    ├── metadata: MetadataConfig
    └── query_decomposition: QueryDecompositionConfig
    ```
**Chi tiết các Config Class**
*   2.1 **VectorStoreConfig**
    *   **Cấu hình vector database**
    ```
        @configclass
        class VectorStoreConfig(ConfigWizard):
            name: str = "milvus"                    # Tên vector store
            url: str = "http://localhost:19530"     # URL kết nối
            nlist: int = 64                         # Số cluster units (IVF)
            nprobe: int = 16                        # Số units để query
            index_type: str = "GPU_CAGRA"           # Loại index
            enable_gpu_index: bool = True           # Dùng GPU cho indexing
            enable_gpu_search: bool = True          # Dùng GPU cho search
            search_type: str = "dense"              # "dense" hoặc "hybrid"
            default_collection_name: str = "multimodal_data"
            ef: int = 100                           # HNSW parameter
    ```
    *   **Giải thích:**
        *   **nlist/nprobe:** Parameters cho IVF (Inverted File) index 
        *   **GPU_CAGRA:** NVIDIA's GPU-accelerated graph-based index
        *   **search_type:**
            *   **dense:** Chỉ dùng vector similarity
            *   **hybrid:** Kết hợp dense + sparse (keyword)
    
*   **2.2 NvIngestConfig**
    *   **Cấu hình NV-Ingest (NVIDIA's document processing service)**
        ```
        @configclass
        class NvIngestConfig(ConfigWizard):
            # Connectivity
            message_client_hostname: str = "localhost"
            message_client_port: int = 7670
            
            # Extraction flags
            extract_text: bool = True
            extract_infographics: bool = False
            extract_tables: bool = True
            extract_charts: bool = True
            extract_images: bool = False
            extract_page_as_image: bool = False
            
            # Modality settings
            structured_elements_modality: str = ""
            image_elements_modality: str = ""
            
            # PDF processing
            pdf_extract_method: str = "None"  # "pdfium", "nemoretriever_parse", "None"
            text_depth: str = "page"          # "page" hoặc "document"
            
            # Splitting
            tokenizer: str = "intfloat/e5-large-unsupervised"
            chunk_size: int = 1024
            chunk_overlap: int = 150
            
            # Captioning (cho images/charts)
            caption_model_name: str = "nvidia/llama-3.1-nemotron-nano-vl-8b-v1"
            caption_endpoint_url: str = "https://integrate.api.nvidia.com/v1/chat/completions"
            
            # Other options
            enable_pdf_splitter: bool = True
            segment_audio: bool = False
            save_to_disk: bool = False
        ```
    *   **Giải thích:**
        *   **NV-Ingest:** Service để extract nội dung từ PDF, images, tables, charts
        *   **text_depth**
            *   **page:** Mỗi page là 1 đơn vị xử lý riêng
            *   **document:** Toàn bộ document là 1 đơn vị
        *   **Captioning:** Tạo mô tả text cho images/charts bằng VLM

*   **2.3 ModelParametersConfig**
    *   **Parameters cho LLM generation**
        ```
            @configclass
            class ModelParametersConfig(ConfigWizard):
                max_tokens: int = 32768          # Max tokens để generate
                temperature: float = 0           # Độ "sáng tạo" (0=deterministic, 1=creative)
                top_p: float = 1.0              # Nucleus sampling threshold
        ```
*   **2.4 LLMConfig**
    *   **Cấu hình Large Language Model**
        ```
        @configclass
        class LLMConfig(ConfigWizard):
            server_url: str = ""
            model_name: str = "nvidia/llama-3.3-nemotron-super-49b-v1.5"
            model_engine: str = "nvidia-ai-endpoints"
            parameters: ModelParametersConfig = ModelParametersConfig()
            
            def get_model_parameters(self) -> dict:
                """Trả về dict parameters để dùng với LLM"""
                return {
                    "max_tokens": self.parameters.max_tokens,
                    "temperature": self.parameters.temperature,
                    "top_p": self.parameters.top_p,
                }
        ```
*   **2.5 QueryRewriterConfig**
    *   **Cấu hình Query Rewriter (viết lại câu hỏi để tối ưu retrieval)**
        ```
        @configclass
        class QueryRewriterConfig(ConfigWizard):
            model_name: str = "nvidia/llama-3.3-nemotron-super-49b-v1.5"
            server_url: str = ""
            enable_query_rewriter: bool = False
        ```
*   **2.6 FilterExpressionGeneratorConfig**
    *   **Cấu hình Generator tạo filter expressions từ natural language**
        ```
        @configclass
        class FilterExpressionGeneratorConfig(ConfigWizard):
            model_name: str = "nvidia/llama-3.3-nemotron-super-49b-v1.5"
            server_url: str = ""
            enable_filter_generator: bool = False
            temperature: float = 0
            top_p: float = 1.0
            max_tokens: int = 32768
        ```

        **Ví dụ:**
        ```
        User: "Tìm tài liệu về AI được viết sau năm 2020"
        → Generator tạo: content_metadata["year"] > 2020 and content_metadata["topic"] like "%AI%"
        ```
*   **2.7 TextSplitterConfig**
    *   **Cấu hình text chunking**
        ```
        @configclass
        class TextSplitterConfig(ConfigWizard):
            model_name: str = "Snowflake/snowflake-arctic-embed-l"
            chunk_size: int = 510           # Số tokens per chunk
            chunk_overlap: int = 200        # Số tokens overlap giữa chunks
        ```
*   **2.8 EmbeddingConfig**
    *   **Cấu hình embedding model**
        ```
        @configclass
        class EmbeddingConfig(ConfigWizard):
            model_name: str = "nvidia/llama-3.2-nv-embedqa-1b-v2"
            model_engine: str = "nvidia-ai-endpoints"
            dimensions: int = 2048          # Số chiều của embedding vector
            server_url: str = ""
        ```
*   **2.9 RankingConfig**
    *   **Cấu hình reranking model**
        ```
        @configclass
        class RankingConfig(ConfigWizard):
            model_name: str = "nvidia/llama-3.2-nv-rerankqa-1b-v2"
            model_engine: str = "nvidia-ai-endpoints"
            server_url: str = ""
            enable_reranker: bool = True
        ```
*   **2.10 RetrieverConfig**
    *   **Cấu hình retrieval pipeline**
        ```
        @configclass
        class RetrieverConfig(ConfigWizard):
            top_k: int = 10                 # Số kết quả cuối cùng trả về
            vdb_top_k: int = 100            # Số kết quả từ vector DB (trước rerank)
            score_threshold: float = 0.25   # Ngưỡng điểm tối thiểu
            nr_url: str = "http://retrieval-ms:8000"  # NeMo Retriever URL
            nr_pipeline: str = "ranked_hybrid"        # "ranked_hybrid" hoặc "hybrid"
        ```

    *    **Pipeline:**
            ```
            Query → Vector DB (100 docs) → Rerank → Filter by threshold → Top 10
            ```
*   **2.11 TracingConfig**
    *   **Cấu hình OpenTelemetry tracing**
        ```
        @configclass
        class TracingConfig(ConfigWizard):
            enabled: bool = False
            otlp_http_endpoint: str = ""
            otlp_grpc_endpoint: str = ""
            prometheus_multiproc_dir: str = "/tmp/prom_data"
        ```
    *   **Dùng để:** Monitor performance, debug, visualize request flow
*   **2.12 VLMConfig**
    *   **Cấu hình Vision-Language Model**
        ```
        @configclass
        class VLMConfig(ConfigWizard):
            server_url: str = "http://localhost:8000/v1"
            model_name: str = "nvidia/llama-3.1-nemotron-nano-vl-8b-v1"
            enable_vlm_response_reasoning: bool = False
            max_total_images: int = 4       # Tổng số images per request
            max_query_images: int = 1       # Số images trong query
            max_context_images: int = 1     # Số images từ context
            vlm_response_as_final_answer: bool = False
        ```
*   **2.13 MinioConfig**
    *   **Cấu hình MinIO (object storage)**
        ```
        @configclass
        class MinioConfig(ConfigWizard):
            endpoint: str = "localhost:9010"
            access_key: str = "minioadmin"
            secret_key: str = "minioadmin"
        ```
*   **2.14 SummarizerConfig**
    *   **Cấu hình summarization**
        ```
        @configclass
        class SummarizerConfig(ConfigWizard):
            model_name: str = "nvidia/llama-3.3-nemotron-super-49b-v1.5"
            server_url: str = ""
            max_chunk_length: int = 50000   # Max chars per chunk
            chunk_overlap: int = 200        # Overlap giữa chunks
        ```
    *   **Use case:** Tóm tắt documents dài trước khi đưa vào RAG
