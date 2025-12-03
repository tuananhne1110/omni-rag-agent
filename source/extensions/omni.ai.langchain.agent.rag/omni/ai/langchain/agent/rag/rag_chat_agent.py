import asyncio
import logging
import os
from typing import List, Optional, Any, Union

from lc_agent import NetworkNode, RunnableNode, RunnableSystemAppend
from langchain_core.messages import AIMessage

from .rag_network_node import RAGModifier, RAGGenNode
from .rag_ingestor import RAGIngestorTool
from .rag_search import RAGSearchTool
from lc_agent import NetworkModifier

logger = logging.getLogger(__name__)

try:
    import sys
    # Suppressed: module loaded log
except Exception:
    pass


class _RAGChatNodeSetupModifier(NetworkModifier):
    """Modifier to setup RAGChatNode with tools when it's first invoked."""
    
    def __init__(self, search_tool, ingestor_tool, selected_collection_ref):
        super().__init__()
        self.search_tool = search_tool
        self.ingestor_tool = ingestor_tool
        self.selected_collection_ref = selected_collection_ref
        self._setup_done = False
    
    def on_pre_invoke(self, network, node):
        """Setup RAGChatNode before first invocation."""
        if isinstance(node, RAGChatNode):
            # Always update tools and collection ref (in case collections changed)
            node.search_tool = self.search_tool
            node.ingestor_tool = self.ingestor_tool
            node.selected_collection_ref = self.selected_collection_ref
            if not self._setup_done:
                self._setup_done = True
                logger.info("[RAG Chat] RAGChatNode setup complete with direct search capability")
            else:
                # Log when collection ref is updated
                current_collections = self.selected_collection_ref() if callable(self.selected_collection_ref) else self.selected_collection_ref
                logger.debug(f"[RAG Chat] Updated RAGChatNode.selected_collection_ref: {current_collections}")


class RAGChatNode(RunnableNode):
    """
    Main chat node for standalone RAG agent.
    
    This node provides conversational interface for nvidia_rag-powered capabilities:
    - Document ingestion via RAGIngestorTool (uses nv-ingest & Milvus)
    - Semantic search via RAGSearchTool (uses nvidia_rag retrieval pipeline)
    - Answer generation with citations (uses nvidia_rag response generator)
    
    SIMPLIFIED FLOW: User asks question -> RAGSearchTool called directly -> Answer returned
    """
    
    chat_model_name: Optional[str] = None
    base_url: Optional[str] = None  # Set as class attribute for NIM endpoint
    
    # Non-serializable attributes (excluded from JSON serialization)
    # These are runtime-only and should not be saved/loaded
    _chat_model: Optional[Any] = None  # ChatNVIDIA instance with explicit base_url
    _search_tool: Optional[RAGSearchTool] = None  # RAG search tool for direct queries
    _ingestor_tool: Optional[RAGIngestorTool] = None  # RAG ingestor tool for document management
    _selected_collection_ref: Optional[Any] = None  # Reference to get selected collection
    
    # Properties for backward compatibility
    @property
    def chat_model(self) -> Optional[Any]:
        return self._chat_model
    
    @chat_model.setter
    def chat_model(self, value: Optional[Any]):
        self._chat_model = value
    
    @property
    def search_tool(self) -> Optional[RAGSearchTool]:
        return self._search_tool
    
    @search_tool.setter
    def search_tool(self, value: Optional[RAGSearchTool]):
        self._search_tool = value
    
    @property
    def ingestor_tool(self) -> Optional[RAGIngestorTool]:
        return self._ingestor_tool
    
    @ingestor_tool.setter
    def ingestor_tool(self, value: Optional[RAGIngestorTool]):
        self._ingestor_tool = value
    
    @property
    def selected_collection_ref(self) -> Optional[Any]:
        return self._selected_collection_ref
    
    @selected_collection_ref.setter
    def selected_collection_ref(self, value: Optional[Any]):
        self._selected_collection_ref = value

    def __init__(self, **kwargs):
        # Resolve model name and endpoint for NIM
        model_name = kwargs.get("chat_model_name") or self._resolve_chat_model_name()
        base_url = kwargs.get("base_url") or self._resolve_llm_endpoint()
        
        # Set in kwargs for parent class
        kwargs["chat_model_name"] = model_name
        kwargs["base_url"] = base_url
        
        super().__init__(**kwargs)
        
        from langchain_nvidia_ai_endpoints import ChatNVIDIA
        from typing import Sequence, Dict, Any
        
        # Try to import NoThinkChatNVIDIA from Chat USD, otherwise define it locally
        try:
            from omni.ai.chat_usd.bundle.register_chat_model import NoThinkChatNVIDIA
            logger.info("[RAG Chat] Using NoThinkChatNVIDIA from Chat USD")
        except ImportError:
            # Define NoThinkChatNVIDIA locally if import fails
            class NoThinkChatNVIDIA(ChatNVIDIA):
                """ChatNVIDIA with /no_think directive prepended to system messages."""
                
                def _get_payload(self, inputs: Sequence[Dict], **kwargs: Any) -> dict:
                    payload = super()._get_payload(inputs, **kwargs)
                    messages = payload.get("messages", [])
                    # Prepend /no_think directive to the first system message
                    if messages:
                        first_message = messages[0]
                        if first_message.get("role") == "system":
                            first_message["content"] = "/no_think\n" + first_message["content"]
                    return payload
            logger.info("[RAG Chat] Using locally defined NoThinkChatNVIDIA")
        
        # Get API key from environment (set by extension.py from extension.toml)
        api_key = os.environ.get("NVIDIA_API_KEY")
        
        logger.info(f"[RAG Chat] Creating NoThinkChatNVIDIA with model={model_name}, base_url={base_url}")
        if api_key:
            logger.info(f"[RAG Chat] Using NVIDIA_API_KEY from environment/extension.toml")
        
        # Create chat model with API key if available
        model_kwargs = {
            "model": model_name,
            "base_url": base_url,
            "temperature": 0.0,
            "max_tokens": 4096
        }
        
        # Add API key if available (ChatNVIDIA reads from env by default, but explicit is better)
        if api_key:
            model_kwargs["api_key"] = api_key
        
        self.chat_model = NoThinkChatNVIDIA(**model_kwargs)
        
        # Also set as instance attributes
        self.chat_model_name = model_name
        self.base_url = base_url
        
        # Initialize RAG tools for direct access (create if not provided)
        self.search_tool = kwargs.get("search_tool") or RAGSearchTool()
        self.ingestor_tool = kwargs.get("ingestor_tool") or RAGIngestorTool()
        
        # Get selected collection reference from parent agent if available
        # This will be set by RAGChatAgent after initialization
        self.selected_collection_ref = kwargs.get("selected_collection_ref")
        
        # Cache last processed question to avoid duplicate backend calls
        self._last_question: Optional[str] = None
        self._last_collections: Optional[tuple] = None
        self._last_answer: Optional[str] = None
        self._last_question_time: float = 0.0
        self._last_question_time: float = 0.0
        
        # SIMPLIFIED System message - no need for complex command generation
        system_message = """You are a helpful RAG (Retrieval-Augmented Generation) assistant.

**Your Role:**
Answer questions using the knowledge base. When users ask questions, the system automatically searches the knowledge base and provides answers with citations.

**How It Works:**
- Users ask questions → System searches knowledge base → You receive search results → You provide clear answers with citations
- For document management (upload, list, delete), use the available tools when needed

**Response Style:**
- Be concise and helpful
- Include citations when referencing documents
- If no relevant information found, suggest checking the collection or uploading more documents
- For document management requests, guide users on how to use the tools
"""


        
        self.inputs.append(RunnableSystemAppend(system_message=system_message))
    
    def invoke(self, input: Any, config: Any = None, **kwargs):
        """
        Override invoke to automatically call RAGSearchTool for questions.
        
        SIMPLIFIED FLOW:
        1. If user input looks like a question, call RAGSearchTool directly
        2. Return answer immediately without LLM command generation
        3. Only use LLM for non-question interactions or follow-up
        """
        from langchain_core.messages import HumanMessage
        
        # Extract user message
        def _find_messages(obj: Any, depth: int = 0) -> Optional[List[Any]]:
            """Recursively search for a list of messages within nested structures."""
            if depth > 5:
                return None
            if isinstance(obj, dict):
                maybe = obj.get("messages")
                if isinstance(maybe, list):
                    return maybe
                for value in obj.values():
                    result = _find_messages(value, depth + 1)
                    if result:
                        return result
            elif isinstance(obj, list):
                for item in obj:
                    result = _find_messages(item, depth + 1)
                    if result:
                        return result
            return None

        def _extract_dict_message(message: Union[dict, Any]) -> Optional[str]:
            """Extract human/user content from dict-based message structures."""
            if not isinstance(message, dict):
                return None
            role = (
                str(message.get("type") or message.get("role") or message.get("name") or "")
            ).lower()
            if role not in ("human", "user", "humanmessage"):
                # Some lc_agent records store role under message["data"]["type"]
                data = message.get("data")
                if isinstance(data, dict):
                    role = str(data.get("type", "")).lower()
            if role not in ("human", "user", "humanmessage"):
                return None
            # Prefer data.content if present
            data = message.get("data")
            content = None
            if isinstance(data, dict):
                content = data.get("content") or data.get("text")
            if content is None:
                content = message.get("content")
            if isinstance(content, list):
                # Join list of text chunks (LangChain sometimes stores content as list of dicts)
                parts = []
                for chunk in content:
                    if isinstance(chunk, dict):
                        parts.append(str(chunk.get("text", "")))
                    else:
                        parts.append(str(chunk))
                content = "".join(parts).strip()
            if isinstance(content, str):
                return content.strip()
            return None

        def _extract_from_parents():
            """Fallback: inspect parent nodes (e.g., RunnableHumanNode) for user content."""
            parents = getattr(self, "parents", [])
            for parent in reversed(parents):
                parent_outputs = getattr(parent, "outputs", None)
                if parent_outputs is None:
                    continue
                if isinstance(parent_outputs, HumanMessage):
                    return parent_outputs.content
                if isinstance(parent_outputs, dict):
                    text = parent_outputs.get("human_message") or parent_outputs.get("content")
                    if isinstance(text, str) and text.strip():
                        return text.strip()
                text = getattr(parent_outputs, "content", None)
                if isinstance(text, str) and text.strip():
                    return text.strip()
            return None

        user_message = None
        if isinstance(input, str):
            user_message = input
        elif isinstance(input, HumanMessage):
            user_message = input.content
        else:
            messages = None
            if hasattr(input, "messages"):
                potential = getattr(input, "messages")
                if isinstance(potential, list):
                    messages = potential
            if messages is None:
                messages = _find_messages(input)
            if messages:
                for msg in reversed(messages):
                    if isinstance(msg, HumanMessage):
                        user_message = msg.content
                        break
                    extracted = _extract_dict_message(msg)
                    if extracted:
                        user_message = extracted
                        break
            elif isinstance(input, list):
                for msg in reversed(input):
                    if isinstance(msg, HumanMessage):
                        user_message = msg.content
                        break
                    extracted = _extract_dict_message(msg)
                    if extracted:
                        user_message = extracted
                        break
            elif isinstance(input, dict):
                # Some lc_agent calls pass {"content": "...", "type": "human"}
                user_message = (
                    input.get("human_message")
                    or _extract_dict_message(input)
                    or input.get("content")
                )
            if not user_message:
                user_message = _extract_from_parents()
        
        if not user_message:
            # Fallback to parent invoke
            extra_info = ""
            if isinstance(input, dict):
                keys = list(input.keys())
                extra_info = f" keys={keys[:5]}"
            elif isinstance(input, list):
                extra_info = f" list_len={len(input)} first_type={type(input[0]) if input else None}"
            elif hasattr(input, "__dict__"):
                extra_info = f" attrs={list(input.__dict__.keys())[:5]}"
            sample = repr(input)
            if len(sample) > 200:
                sample = sample[:200] + "..."
            logger.warning(f"[RAG Chat] Could not extract user message from input type={type(input)}{extra_info}; falling back to default LLM flow")
            try:
                import sys
                # Suppressed: debug log
            except Exception:
                pass
            return super().invoke(input, config, **kwargs)
        
        user_message = str(user_message).strip()
        
        # Check if it's a question (simple heuristic)
        is_question = (
            user_message.endswith("?") or
            user_message.lower().startswith(("what", "how", "why", "when", "where", "who", "which", "can", "could", "should", "would", "is", "are", "do", "does", "did")) or
            "?" in user_message
        )
        
        # Check if it's a document management request
        is_management = any(keyword in user_message.lower() for keyword in [
            "upload", "list", "delete", "create collection", "show documents", "list collections"
        ])
        
        selected_collections = None
        collection_signature: Optional[tuple] = None
        if is_question and not is_management and self.selected_collection_ref:
            raw_selection = self.selected_collection_ref() if callable(self.selected_collection_ref) else self.selected_collection_ref
            if isinstance(raw_selection, list):
                selected_collections = raw_selection
            elif raw_selection:
                selected_collections = [raw_selection]
            if selected_collections:
                collection_signature = tuple(selected_collections)
        
        if (
            is_question and not is_management and
            self._should_return_cached_answer(user_message, collection_signature)
        ):
            # Avoid logging duplicate messages repeatedly; only cache the fact that we skipped
            return AIMessage(content=self._last_answer)
        
        logger.info(f"[RAG Chat] RAGChatNode.invoke called with message: '{user_message}'")
        logger.info(f"[RAG Chat] is_question={is_question}, is_management={is_management}, selected_collection_ref={self.selected_collection_ref}")
        try:
            import sys
            # Suppressed: debug logs
        except Exception:
            pass
        
        # If it's a question, call RAGSearchTool directly
        if is_question and not is_management:
            logger.info(f"[RAG Chat] Entering question handling branch")
            try:
                # Get selected collections (can be list or single string for backward compatibility)
                if selected_collections is None:
                    if self.selected_collection_ref:
                        raw_selection = self.selected_collection_ref() if callable(self.selected_collection_ref) else self.selected_collection_ref
                        if isinstance(raw_selection, list):
                            selected_collections = raw_selection
                        elif raw_selection:
                            selected_collections = [raw_selection]
                    if selected_collections:
                        logger.info(f"[RAG Chat] Got selected_collections from selected_collection_ref: {selected_collections}")
                    else:
                        logger.warning("[RAG Chat] selected_collection_ref is None or empty!")
                
                # Handle both list and single string (backward compatibility)
                collection_names = None
                collection_name = None
                if isinstance(selected_collections, list):
                    collection_names = selected_collections if selected_collections else None
                    collection_name = selected_collections[0] if selected_collections else None
                    logger.info(f"[RAG Chat] Parsed as list: collection_names={collection_names}, collection_name={collection_name}")
                elif selected_collections:
                    collection_name = selected_collections
                    collection_names = [selected_collections]
                    logger.info(f"[RAG Chat] Parsed as string: collection_name={collection_name}, collection_names={collection_names}")
                else:
                    logger.warning(f"[RAG Chat] selected_collections is None or empty: {selected_collections}")
                    try:
                        import sys
                        # Suppressed: debug log
                    except Exception:
                        pass
                
                if not collection_names and not collection_name:
                    # Try to get default collection from config
                    try:
                        from omni.kit.settings import get_settings_manager
                        settings = get_settings_manager()
                        collection_name = settings.get("omni.ai.langchain.agent.rag", "default_collection")
                        if collection_name:
                            collection_names = [collection_name]
                    except:
                        pass
                
                if not collection_names and not collection_name:
                    # Return helpful message
                    return AIMessage(content="Please select a collection first using the collection selector in the UI, or specify a collection name in your question.")
                
                # Call RAGSearchTool with selected collections
                # Use collection_names if multiple, otherwise collection_name for backward compatibility
                search_params = {
                    "query": user_message,
                    "search_only": False,  # Generate answer with citations
                    "enable_reranker": True,
                    "enable_citations": True,
                }
                if collection_names and len(collection_names) > 1:
                    # Multi-collection search
                    search_params["collection_names"] = collection_names
                else:
                    # Single collection search (backward compatible)
                    search_params["collection_name"] = collection_name or (collection_names[0] if collection_names else None)
                
                # Prevent duplicate backend calls when the same question is reprocessed
                collection_signature = tuple(collection_names or ([collection_name] if collection_name else []))
                if (
                    self._last_question == user_message
                    and self._last_collections == collection_signature
                    and self._last_answer is not None
                ):
                    logger.info("[RAG Chat] Duplicate question detected with identical collection scope; returning cached answer.")
                    return AIMessage(content=self._last_answer)
                
                # Only log the direct search once we're sure it's not a duplicate replay
                if search_params.get("collection_names"):
                    logger.info(f"[RAG Chat] Direct search: query='{user_message}', collections={search_params['collection_names']}")
                else:
                    logger.info(f"[RAG Chat] Direct search: query='{user_message}', collection='{search_params.get('collection_name')}'")
                    try:
                        import sys
                        # Suppressed: debug log
                    except Exception:
                        pass
                
                logger.info(f"[RAG Chat] Calling RAGSearchTool.invoke with params: {search_params}")
                logger.info(f"[RAG Chat] search_tool type: {type(self.search_tool)}")
                logger.info(f"[RAG Chat] search_tool._rag_client: {getattr(self.search_tool, '_rag_client', 'NOT_SET')}")
                try:
                    import sys
                    # Suppressed: debug log
                except Exception:
                    pass
                
                try:
                    result = self.search_tool.invoke(search_params)
                    logger.info(f"[RAG Chat] RAGSearchTool returned result (length: {len(str(result)) if result else 0})")
                    logger.info(f"[RAG Chat] RAGSearchTool result preview: {str(result)[:200] if result else 'None'}...")
                    
                    # Cache last response
                    self._last_question = user_message
                    self._last_collections = collection_signature
                    self._last_answer = result
                    import time
                    self._last_question_time = time.time()
                    
                    # Return answer directly
                    return AIMessage(content=result)
                except Exception as search_error:
                    logger.error(f"[RAG Chat] RAGSearchTool.invoke failed: {search_error}")
                    import traceback
                    logger.error(f"[RAG Chat] Traceback: {traceback.format_exc()}")
                    return AIMessage(content=f"Error during search: {str(search_error)}")
                
            except Exception as e:
                logger.error(f"[RAG Chat] Error in direct search: {e}")
                import traceback
                traceback.print_exc()
                # Fallback to parent invoke
                return super().invoke(input, config, **kwargs)
        
        # For non-questions or management requests, use normal LLM flow
        logger.info(f"[RAG Chat] Not a question or is management request, using normal LLM flow")
        try:
            import sys
            # Suppressed: debug log
        except Exception:
            pass
        return super().invoke(input, config, **kwargs)
    
    def _clear_response_cache(self):
        self._last_question = None
        self._last_collections = None
        self._last_answer = None
        self._last_question_time = 0.0
    
    def _should_return_cached_answer(self, message: str, collection_signature: Optional[tuple]) -> bool:
        if self._last_answer is None:
            return False
        if self._last_question != message:
            return False
        if collection_signature is None:
            if self._last_collections is not None:
                return False
        else:
            if self._last_collections != collection_signature:
                return False
        import time
        if (time.time() - self._last_question_time) > 2.0:
            return False
        return True

    async def ainvoke(self, input: Any, config: Any = None, **kwargs):
        """
        Ensure async execution path uses the same direct-search logic as invoke().
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: self.invoke(input, config, **kwargs),
        )

    async def astream(self, input: Any, config: Any = None, **kwargs):
        """
        Provide streaming interface that still uses direct-search path.
        """
        result = await self.ainvoke(input, config, **kwargs)
        if isinstance(result, (list, tuple)):
            for chunk in result:
                yield chunk
            return
        yield result
    
    def _get_chat_model(self, chat_model_name: str, chat_model_input: Any, invoke_input: Any, config: Any):
        """
        CRITICAL OVERRIDE: Return self.chat_model instead of creating new one.
        
        This ensures RunnableNode uses our pre-configured ChatNVIDIA instance
        with correct base_url instead of creating a new one without base_url.
        """
        if self.chat_model is not None:
            logger.debug(f"[RAG Chat] Using pre-configured chat_model with base_url={self.base_url}")
            return self.chat_model
        
        # Fallback (should not happen)
        logger.warning("[RAG Chat] self.chat_model is None, falling back to parent _get_chat_model()")
        return super()._get_chat_model(chat_model_name, chat_model_input, invoke_input, config)

    @staticmethod
    def _resolve_chat_model_name() -> Optional[str]:
        """
        Resolve chat model for RAG Chat - ONLY uses NIM models on workstation.
        
        Does NOT read from Chat USD settings - completely independent!

        Priority:
        1. Environment variable NVIDIA_RAG_CHAT_MODEL (for custom override)
        2. Read from nvidia_rag config (default_config.yaml)
        3. Hardcoded fallback to Nemotron NIM model
        
        Note: This model name is used for RunnableNode registration with lc_agent,
        but actual LLM calls go through nvidia_rag server's NIM endpoints.
        """
        # Priority 1: Environment variable override
        env_model = os.getenv("NVIDIA_RAG_CHAT_MODEL")
        if env_model:
            logger.info(f"[RAG Chat] Using model from env var: {env_model}")
            return env_model
        
        # Priority 2: Try to read from nvidia_rag config
        try:
            from nvidia_rag.utils.common import get_config
            
            config = get_config()
            if config and hasattr(config, 'llm') and hasattr(config.llm, 'model_name'):
                model_name = config.llm.model_name
                logger.info(f"[RAG Chat] Using model from nvidia_rag config: {model_name}")
                return model_name
        except Exception as e:
            logger.debug(f"[RAG Chat] Could not read nvidia_rag config: {e}")
        
        # Priority 3: Hardcoded fallback to NIM Nemotron model
        # This matches the default in default_config.yaml
        fallback_model = "nvidia/llama-3.3-nemotron-super-49b-v1.5"
        logger.info(f"[RAG Chat] Using hardcoded fallback model: {fallback_model}")
        return fallback_model
    
    @staticmethod
    def _resolve_llm_endpoint() -> str:
        """
        Resolve LLM endpoint for RAG Chat - ONLY uses local NIM on workstation.
        
        This is CRITICAL to prevent connecting to NVIDIA API Catalog (403 Forbidden)!

        Priority:
        1. Environment variable NVIDIA_RAG_LLM_ENDPOINT
        2. Extension settings (exts.omni.ai.langchain.agent.rag.llm_endpoint)
        3. nvidia_rag config (default_config.yaml)
        4. Hardcoded fallback to workstation NIM (10.0.0.5:8999)
        """
        # Priority 1: Check environment variable
        env_endpoint = os.getenv("NVIDIA_RAG_LLM_ENDPOINT")
        if env_endpoint:
            logger.info(f"[RAG Chat] Using LLM endpoint from env var: {env_endpoint}")
            return env_endpoint
        
        # Priority 2: Check extension settings
        try:
            import carb.settings
            settings = carb.settings.get_settings()
            ext_endpoint = settings.get("/exts/omni.ai.langchain.agent.rag/llm_endpoint")
            if ext_endpoint and ext_endpoint.strip():
                logger.info(f"[RAG Chat] Using LLM endpoint from extension settings: {ext_endpoint}")
                return ext_endpoint
        except Exception as e:
            logger.debug(f"[RAG Chat] Could not read extension settings: {e}")
        
        # Priority 3: Try to read from nvidia_rag config
        try:
            from nvidia_rag.utils.common import get_config
            
            config = get_config()
            if config and hasattr(config, 'llm') and hasattr(config.llm, 'server_url'):
                endpoint = config.llm.server_url
                if endpoint and endpoint.strip():
                    logger.info(f"[RAG Chat] Using LLM endpoint from nvidia_rag config: {endpoint}")
                    return endpoint
        except Exception as e:
            logger.debug(f"[RAG Chat] Could not read nvidia_rag config: {e}")
        
        # Priority 4: Hardcoded fallback to workstation NIM
        # This matches the default in default_config.yaml
        fallback_endpoint = "http://10.0.0.5:8999/v1"
        logger.info(f"[RAG Chat] Using hardcoded fallback endpoint: {fallback_endpoint}")
        return fallback_endpoint


class RAGChatAgent(NetworkNode):
    
    default_node: str = "RAGChatNode"
    multishot: bool = True  # Enable multi-turn conversations
    
    # This agent handles everything internally via RAGChatNode + nvidia_rag
    route_nodes: List[str] = [] 
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
        # Initialize nvidia_rag-powered tools (independent from Chat USD tools)
        self._ingestor_tool = RAGIngestorTool()  # Uses nv-ingest + Milvus
        self._search_tool = RAGSearchTool()      # Uses nvidia_rag retrieval + generation
        
        # Selected collections for RAG operations (can be set via UI or commands)
        # Support multiple collections for multi-collection search
        self._selected_collections: List[str] = []
        
        # NOTE:
        # RAGChatAgent no longer relies on command-style @RAGSearch@ invocations.
        # Direct search/answer logic is handled inside RAGChatNode,
        # so attaching the legacy RAGModifier here would create feedback loops
        # (it injects RunnableHumanNode results that RAGChatNode then treats as new questions).
        # For backward compatibility, developers who still need command parsing can
        # pass enable_command_modifier=True via kwargs.
        enable_command_modifier = kwargs.get("enable_command_modifier", False)
        if enable_command_modifier:
            self.add_modifier(RAGModifier(
                ingestor_tool=self._ingestor_tool,
                search_tool=self._search_tool,
                selected_collection_ref=lambda: self._selected_collections[0] if self._selected_collections else None
            ))
        
        # Add modifier to setup RAGChatNode when it's created
        self.add_modifier(_RAGChatNodeSetupModifier(
            search_tool=self._search_tool,
            ingestor_tool=self._ingestor_tool,
            selected_collection_ref=lambda: self._selected_collections  # Pass list for multi-collection support
        ))
        
        # Collection selector widget (will be created when needed)
        self._collection_selector_widget = None
        
        # Register this agent instance with extension for collection selection
        try:
            from .extension import _extension_instance
            if _extension_instance:
                _extension_instance.set_rag_chat_agent(self)
                logger.info("[RAG Chat] Registered with extension for collection selection")
        except Exception as e:
            logger.debug(f"Could not register with extension: {e}")
        
        # Set metadata for Chat USD UI registration
        self.metadata["description"] = (
            "RAG Chat - Independent document Q&A powered by nvidia_rag. "
            "Upload documents, manage collections, and ask questions with AI answers backed by citations. "
            "Uses nvidia_rag backend (not Chat USD tools)."
        )
        
        self.metadata["examples"] = [
            "Upload my documentation to a collection",
            "What does my knowledge base say about X?",
            "List all documents in my collection",
            "Search for information about Y in collection Z",
            "Create a new collection for my documents",
        ]
        
        # Display name for Chat USD UI dropdown
        self.metadata["display_name"] = "RAG Chat (nvidia_rag)"
        
        # Category for organization in Chat USD UI
        self.metadata["category"] = "Knowledge Management"
        
        # Mark as independent from Chat USD tools
        self.metadata["independent_agent"] = True
        self.metadata["uses_chat_usd_tools"] = False  # Does NOT use USDCode/USDSearch/SceneInfo
        self.metadata["backend"] = "nvidia_rag"  # Uses nvidia_rag server for all operations
        
        # Add collection selector widget reference to metadata for UI integration
        # UI can access this widget via: agent.get_collection_selector_widget()
        self.metadata["has_collection_selector"] = True
        self.metadata["collection_selector_method"] = "get_collection_selector_widget"
    
    def set_selected_collections(self, collection_names: List[str]):
        """
        Set the selected collections for RAG operations.
        
        When collections are selected, they will be automatically used for searches.
        Supports multi-collection search.
        
        Args:
            collection_names: List of collection names to use, or empty list to clear selection
        """
        self._selected_collections = collection_names.copy() if collection_names else []
        logger.info(f"[RAG Chat] Selected collections set to: {self._selected_collections}")
        
        # Update RAGChatNode if it exists (modifier will setup on first invoke)
        # Note: self.nodes is a list, not a dict
        updated = False
        for node in self.nodes:
            if isinstance(node, RAGChatNode):
                node.selected_collection_ref = lambda: self._selected_collections
                node._clear_response_cache()
                updated = True
                logger.info(f"[RAG Chat] Updated RAGChatNode.selected_collection_ref to return: {self._selected_collections}")
                break
        
        if not updated:
            logger.debug(f"[RAG Chat] RAGChatNode not found yet (will be setup by modifier on first invoke). Collections will be: {self._selected_collections}")
    
    def set_selected_collection(self, collection_name: Optional[str]):
        """
        Set a single selected collection (backward compatibility).
        
        Args:
            collection_name: Name of the collection to use, or None to clear selection
        """
        if collection_name:
            self.set_selected_collections([collection_name])
        else:
            self.set_selected_collections([])
    
    def get_selected_collections(self) -> List[str]:
        """Get the currently selected collections."""
        return self._selected_collections.copy()
    
    def get_selected_collection(self) -> Optional[str]:
        """Get the first selected collection (backward compatibility)."""
        return self._selected_collections[0] if self._selected_collections else None
    
    def get_collection_selector_widget(self):
        """
        Get or create the collection selector widget.
        
        This widget can be embedded in the chat UI to allow users to select collections.
        """
        if self._collection_selector_widget is None:
            try:
                from .ui.rag_collection_selector import RAGCollectionSelectorWidget
                self._collection_selector_widget = RAGCollectionSelectorWidget()
                # Set callback to update selected collection when user changes it
                # Set callback to update selected collections when user changes them
                # Callback receives List[str] for multi-collection support
                self._collection_selector_widget.set_collection_changed_callback(
                    self.set_selected_collections
                )
                logger.info("[RAG Chat] Created collection selector widget")
            except Exception as e:
                logger.error(f"Failed to create collection selector widget: {e}")
                return None
        
        return self._collection_selector_widget

