"""
RAG Search Tool - wraps nvidia_rag search/generation APIs for LangChain tools.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Generator, List, Optional, Type

from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

try:
    from nvidia_rag.rag_server.main import NvidiaRAG  # type: ignore
except Exception as import_error:  # pragma: no cover - best effort import
    NvidiaRAG = None  # type: ignore
    logger.error("Failed to import NvidiaRAG: %s", import_error)


class RAGSearchInput(BaseModel):
    """Input schema for the RAG Search tool."""

    query: str = Field(description="User query to search or answer")
    search_only: bool = Field(
        default=False, description="If True, perform search without generation"
    )
    collection_name: Optional[str] = Field(
        default=None, description="Single collection to search"
    )
    collection_names: Optional[List[str]] = Field(
        default=None, description="List of collections for multi-collection search"
    )
    top_k: int = Field(default=10, ge=1, description="Top documents for reranker")
    vdb_top_k: int = Field(
        default=40, ge=1, description="Top documents to fetch from vector DB"
    )
    enable_reranker: bool = True
    enable_citations: bool = True
    enable_query_rewriting: bool = False
    enable_guardrails: bool = False
    enable_vlm_inference: bool = False
    enable_filter_generator: bool = False
    enable_query_decomposition: bool = False
    filter_expr: Optional[str] = None
    confidence_threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    top_p: float = Field(default=1.0, ge=0.1, le=1.0)
    max_tokens: int = Field(default=4096, ge=0)
    embedding_model: Optional[str] = None
    embedding_endpoint: Optional[str] = None
    reranker_model: Optional[str] = None
    reranker_endpoint: Optional[str] = None
    vlm_model: Optional[str] = None
    vlm_endpoint: Optional[str] = None


class RAGSearchTool(BaseTool):
    """
    LangChain tool for Retrieval-Augmented Generation search & QA.

    Provides two primary capabilities:
    - Semantic document search (search_only=True)
    - Answer generation with citations (search_only=False)
    """

    name: str = "RAGSearch"
    description: str = (
        "Perform document search or question answering using NVIDIA RAG backend."
    )
    args_schema: Type[BaseModel] = RAGSearchInput

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self._rag_client: Optional[NvidiaRAG] = None
        self._init_rag_client()

    # ------------------------------------------------------------------
    # Initialization helpers
    # ------------------------------------------------------------------
    def _init_rag_client(self) -> None:
        """Instantiate NvidiaRAG client once."""
        if self._rag_client is not None:
            return

        if NvidiaRAG is None:
            logger.error("NvidiaRAG is unavailable - cannot initialize search client.")
            return

        try:
            self._rag_client = NvidiaRAG()
            logger.info("RAG Search client initialized successfully")
        except Exception as e:  # pragma: no cover - best effort
            logger.error("Failed to initialize NvidiaRAG client: %s", e)
            self._rag_client = None

    # ------------------------------------------------------------------
    # LangChain tool interface
    # ------------------------------------------------------------------
    def _run(
        self,
        query: str,
        search_only: bool = False,
        collection_name: Optional[str] = None,
        collection_names: Optional[List[str]] = None,
        top_k: int = 10,
        vdb_top_k: int = 40,
        enable_reranker: bool = True,
        enable_citations: bool = True,
        enable_query_rewriting: bool = False,
        enable_guardrails: bool = False,
        enable_vlm_inference: bool = False,
        enable_filter_generator: bool = False,
        enable_query_decomposition: bool = False,
        filter_expr: Optional[str] = None,
        confidence_threshold: float = 0.0,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 4096,
        embedding_model: Optional[str] = None,
        embedding_endpoint: Optional[str] = None,
        reranker_model: Optional[str] = None,
        reranker_endpoint: Optional[str] = None,
        vlm_model: Optional[str] = None,
        vlm_endpoint: Optional[str] = None,
    ) -> str:
        """Entry point for LangChain sync calls."""

        if not query:
            return "Error: Query is required"

        if self._rag_client is None:
            return "Error: RAG Search client not initialized. Please ensure nvidia_rag is installed."

        params = {
            "query": query,
            "collection_name": collection_name,
            "collection_names": collection_names,
            "reranker_top_k": top_k,
            "vdb_top_k": vdb_top_k,
            "enable_reranker": enable_reranker,
            "enable_citations": enable_citations,
            "enable_query_rewriting": enable_query_rewriting,
            "enable_guardrails": enable_guardrails,
            "enable_vlm_inference": enable_vlm_inference,
            "enable_filter_generator": enable_filter_generator,
            "enable_query_decomposition": enable_query_decomposition,
            "filter_expr": filter_expr,
            "confidence_threshold": confidence_threshold,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "embedding_model": embedding_model,
            "embedding_endpoint": embedding_endpoint,
            "reranker_model": reranker_model,
            "reranker_endpoint": reranker_endpoint,
            "vlm_model": vlm_model,
            "vlm_endpoint": vlm_endpoint,
        }

        if search_only:
            return self._search_documents(**params)
        return self._generate_answer(**params)

    async def _arun(self, *args: Any, **kwargs: Any) -> str:
        """Async wrapper simply uses sync path."""
        return self._run(*args, **kwargs)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _resolve_collections(
        self,
        collection_name: Optional[str],
        collection_names: Optional[List[str]],
    ) -> Optional[List[str]]:
        if collection_names:
            return collection_names
        if collection_name:
            return [collection_name]
        return None

    def _search_documents(self, **kwargs: Any) -> str:
        """Execute semantic search only."""
        assert self._rag_client is not None

        query = kwargs.pop("query")
        collection_name = kwargs.pop("collection_name")
        collection_names = kwargs.pop("collection_names")

        search_collections = self._resolve_collections(collection_name, collection_names)
        logger.info(
            "[RAG Search] Searching query='%s' collections=%s",
            query,
            search_collections,
        )

        try:
            logger.info(
                "[RAG Search] -> NvidiaRAG.search(query=%s, collection_names=%s)",
                query,
                search_collections,
            )
            try:
                import sys
                print(f"[RAG Search][print] search query='{query}' collections={search_collections}", file=sys.stderr)
            except Exception:
                pass
            result = self._rag_client.search(
                query=query,
                collection_names=search_collections,
                reranker_top_k=kwargs.get("reranker_top_k"),
                vdb_top_k=kwargs.get("vdb_top_k"),
                enable_reranker=kwargs.get("enable_reranker", True),
                enable_query_rewriting=kwargs.get("enable_query_rewriting", False),
                enable_filter_generator=kwargs.get("enable_filter_generator", False),
                filter_expr=kwargs.get("filter_expr") or "",
                confidence_threshold=kwargs.get("confidence_threshold", 0.0),
                embedding_model=kwargs.get("embedding_model"),
                embedding_endpoint=kwargs.get("embedding_endpoint"),
                reranker_model=kwargs.get("reranker_model"),
                reranker_endpoint=kwargs.get("reranker_endpoint"),
            )
            return self._format_search_results(result, query)
        except Exception as e:  # pragma: no cover - runtime safety
            logger.error("Document search failed: %s", e, exc_info=True)
            return f"Error searching documents: {e}"

    def _generate_answer(self, **kwargs: Any) -> str:
        """Execute full RAG QA pipeline."""
        assert self._rag_client is not None

        query = kwargs.pop("query")
        collection_name = kwargs.pop("collection_name")
        collection_names = kwargs.pop("collection_names")

        search_collections = self._resolve_collections(collection_name, collection_names)
        logger.info(
            "[RAG Search] Generating answer for query='%s' collections=%s",
            query,
            search_collections,
        )

        messages = [{"role": "user", "content": query}]
        generate_kwargs = {
            "messages": messages,
            "collection_names": search_collections,
            "use_knowledge_base": True,
            "reranker_top_k": kwargs.get("reranker_top_k"),
            "vdb_top_k": kwargs.get("vdb_top_k"),
            "enable_reranker": kwargs.get("enable_reranker", True),
            "enable_citations": kwargs.get("enable_citations", True),
            "enable_query_rewriting": kwargs.get("enable_query_rewriting", False),
            "enable_guardrails": kwargs.get("enable_guardrails", False),
            "enable_vlm_inference": kwargs.get("enable_vlm_inference", False),
            "enable_filter_generator": kwargs.get("enable_filter_generator", False),
            "enable_query_decomposition": kwargs.get(
                "enable_query_decomposition", False
            ),
            "filter_expr": kwargs.get("filter_expr") or "",
            "confidence_threshold": kwargs.get("confidence_threshold", 0.0),
            "temperature": kwargs.get("temperature", 0.0),
            "top_p": kwargs.get("top_p", 1.0),
            "max_tokens": kwargs.get("max_tokens", 4096),
        }

        # Optional overrides
        if kwargs.get("embedding_model"):
            generate_kwargs["embedding_model"] = kwargs["embedding_model"]
        if kwargs.get("embedding_endpoint"):
            generate_kwargs["embedding_endpoint"] = kwargs["embedding_endpoint"]
        if kwargs.get("reranker_model"):
            generate_kwargs["reranker_model"] = kwargs["reranker_model"]
        if kwargs.get("reranker_endpoint"):
            generate_kwargs["reranker_endpoint"] = kwargs["reranker_endpoint"]
        if kwargs.get("vlm_model"):
            generate_kwargs["vlm_model"] = kwargs["vlm_model"]
        if kwargs.get("vlm_endpoint"):
            generate_kwargs["vlm_endpoint"] = kwargs["vlm_endpoint"]

        try:
            logger.info(
                "[RAG Search] -> NvidiaRAG.generate(collection_names=%s)",
                search_collections,
            )
            try:
                import sys
                print(f"[RAG Search][print] generate query='{query}' collections={search_collections}", file=sys.stderr)
            except Exception:
                pass
            generator = self._rag_client.generate(**generate_kwargs)
            return self._consume_generator(generator)
        except Exception as e:  # pragma: no cover - runtime safety
            logger.error("RAG generation failed: %s", e, exc_info=True)
            return f"Error generating answer: {e}"

    def _consume_generator(self, generator: Any) -> str:
        """Convert streaming generator (or response object) to string output."""
        if hasattr(generator, "generator"):
            generator = generator.generator

        if isinstance(generator, BaseModel):
            return self._format_chain_response(generator)
        if isinstance(generator, dict):
            return self._format_chain_response(generator)
        if isinstance(generator, str):
            return generator.strip() or "No answer generated."

        try:
            iterator = iter(generator)
        except TypeError:
            return str(generator)

        chunk_buffer: List[str] = []
        final_response: Optional[str] = None
        last_citations: Optional[str] = None

        try:
            for item in iterator:
                if isinstance(item, str):
                    stripped = item.strip()
                    if not stripped or stripped == "[DONE]":
                        continue
                    if stripped.startswith("data:"):
                        stripped = stripped[5:].strip()
                        if not stripped or stripped == "[DONE]":
                            continue
                        try:
                            item = json.loads(stripped)
                        except Exception:
                            chunk_buffer.append(stripped)
                            continue
                    else:
                        chunk_buffer.append(stripped)
                        continue

                if isinstance(item, BaseModel):
                    item = item.dict()

                if isinstance(item, dict):
                    obj_type = item.get("object", "")
                    if obj_type.endswith(".chunk"):
                        chunk_text = self._extract_chunk_text(item)
                        if chunk_text:
                            chunk_buffer.append(chunk_text)
                        continue

                    if "choices" in item:
                        formatted = self._format_chain_response(item)
                        if formatted:
                            final_response = formatted
                        citations = item.get("citations")
                        if citations:
                            last_citations = self._format_citations(citations)
                        continue

                    content = item.get("content") or item.get("text")
                    if isinstance(content, str):
                        chunk_buffer.append(content)
                    else:
                        chunk_buffer.append(json.dumps(item))
                else:
                    chunk_buffer.append(str(item))
        except Exception as e:
            logger.error("Failed to consume generator: %s", e, exc_info=True)

        text = final_response or "".join(chunk_buffer).strip()
        if last_citations and last_citations not in text:
            text = f"{text}\n\n{last_citations}" if text else last_citations

        return text or "No answer generated."

    def _format_chain_response(self, response: Any) -> str:
        """Format Chain/LLM response objects into readable text."""
        try:
            if isinstance(response, BaseModel):
                response_dict = response.dict()
            elif isinstance(response, dict):
                response_dict = response
            else:
                return str(response)

            choices = response_dict.get("choices")
            if choices:
                texts: List[str] = []
                for choice in choices:
                    message = choice.get("message") or {}
                    content = message.get("content")
                    if isinstance(content, list):
                        parts = []
                        for part in content:
                            if isinstance(part, dict):
                                parts.append(str(part.get("text") or part.get("content") or ""))
                            else:
                                parts.append(str(part))
                        content = "".join(parts)
                    if isinstance(content, str):
                        content = content.strip()
                        if content:
                            texts.append(content)
                formatted = "\n".join(texts).strip()

                citations = response_dict.get("citations") or {}
                results = citations.get("results") if isinstance(citations, dict) else None
                if formatted and results:
                    formatted += "\n\nSources:\n"
                    for idx, result in enumerate(results, 1):
                        if not isinstance(result, dict):
                            continue
                        name = (
                            result.get("document_name")
                            or result.get("document_id")
                            or f"Document {idx}"
                        )
                        formatted += f"{idx}. {name}\n"

                if formatted:
                    if response_dict.get("citations"):
                        formatted += "\n\n" + self._format_citations(
                            response_dict["citations"]
                        )
                    return formatted.strip()

            return json.dumps(response_dict, indent=2)
        except Exception as e:
            logger.debug("Failed to format chain response: %s", e)
            return str(response)

    def _format_citations(self, citations: Any) -> str:
        if isinstance(citations, BaseModel):
            citations = citations.dict()
        if not isinstance(citations, dict):
            return ""

        results = citations.get("results")
        if not results:
            return ""

        lines = ["Sources:"]
        for idx, result in enumerate(results, 1):
            if isinstance(result, BaseModel):
                result = result.dict()
            if not isinstance(result, dict):
                continue
            name = (
                result.get("document_name")
                or result.get("document_id")
                or f"Document {idx}"
            )
            lines.append(f"{idx}. {name}")
        return "\n".join(lines).strip()

    def _extract_chunk_text(self, payload: Dict[str, Any]) -> str:
        texts: List[str] = []
        for choice in payload.get("choices", []):
            delta = choice.get("delta") or {}
            content = self._flatten_content(delta.get("content"))
            if content:
                texts.append(content)
        return "".join(texts)

    def _flatten_content(self, content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, dict):
                    parts.append(
                        str(item.get("text") or item.get("content") or "")
                    )
                else:
                    parts.append(str(item))
            return "".join(parts)
        return str(content) if content else ""

    def _format_search_results(self, result: Any, query: str) -> str:
        """Format search results into user-friendly string."""
        if result is None:
            return "No results found."

        if isinstance(result, str):
            return result

        try:
            if isinstance(result, dict):
                documents = result.get("documents") or result.get("results")
                if documents:
                    formatted = [f"Search results for '{query}':"]
                    for idx, doc in enumerate(documents, 1):
                        title = doc.get("title") or doc.get("document_name") or f"Doc {idx}"
                        score = doc.get("score")
                        snippet = doc.get("content") or doc.get("text") or ""
                        formatted.append(
                            f"{idx}. {title} (score={score})\n   {snippet[:300]}..."
                        )
                    return "\n".join(formatted)
            # Fallback to JSON string
            return json.dumps(result, indent=2)
        except Exception as e:  # pragma: no cover - best effort
            logger.error("Failed to format search results: %s", e, exc_info=True)
            return str(result)

