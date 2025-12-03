"""
NVIDIA RAG Agent Extension - Final Fix for Configuration Loading

This extension integrates the full nvidia_rag functionality into kit-usd-agents.
"""

import logging
import sys
import os

# CRITICAL: Create observability stubs IMMEDIATELY, before any other imports
# This prevents import errors when nvidia_rag modules try to import observability
def _create_observability_stubs_early():
    """Create stub modules for observability to prevent import errors."""
    try:
        import types
        # Only create if not already in sys.modules
        if 'observability' not in sys.modules:
            observability_module = types.ModuleType('observability')
            # Make it a package by adding __path__ attribute
            observability_module.__path__ = []
            sys.modules['observability'] = observability_module
        
        if 'observability.otel_metrics' not in sys.modules:
            otel_metrics_module = types.ModuleType('observability.otel_metrics')
            class OtelMetricsStub:
                def __init__(self, *args, **kwargs):
                    pass
                def __getattr__(self, name):
                    return lambda *args, **kwargs: None
            otel_metrics_module.OtelMetrics = OtelMetricsStub
            sys.modules['observability.otel_metrics'] = otel_metrics_module
        
        if 'observability.langchain_instrumentor' not in sys.modules:
            langchain_instrumentor_module = types.ModuleType('observability.langchain_instrumentor')
            class LangchainInstrumentorStub:
                def __init__(self, *args, **kwargs):
                    pass
                def __getattr__(self, name):
                    return lambda *args, **kwargs: None
            langchain_instrumentor_module.LangchainInstrumentor = LangchainInstrumentorStub
            sys.modules['observability.langchain_instrumentor'] = langchain_instrumentor_module
        
        return True
    except Exception as stub_e:
        # Can't use logger here, use print
        try:
            print(f"[RAG EXTENSION] Could not create early observability stubs: {stub_e}", file=sys.stderr)
        except:
            pass
        return False

# Create stubs immediately
_create_observability_stubs_early()

# Now import other modules
import carb
import omni.ext
import omni.kit.menu.utils
import omni.ui as ui
import tempfile
from typing import Optional, List
from lc_agent import get_node_factory

# Global reference to extension instance (for RAG Manager to access)
_extension_instance = None

# --- PHẦN 1: THIẾT LẬP MÔI TRƯỜNG NGAY LẬP TỨC (GLOBAL SCOPE) ---
# Chạy ngay khi file được import để đảm bảo nvidia_rag nhận được cấu hình

def _setup_environment_immediately():
    """Sets up environment variables before any RAG modules are imported."""
    
    # 1. Cấu hình IP Workstation (NIM Self-hosted)
    NIM_HOST = "10.0.0.5"
    
    env_vars = {
        # RAG Backend Logic
        "LLM_SERVERURL": f"http://{NIM_HOST}:8999/v1",
        "APP_EMBEDDINGS_SERVERURL": f"http://{NIM_HOST}:9080/v1",
        "APP_RANKING_SERVERURL": f"http://{NIM_HOST}:1976/v1",
        "APP_VLM_SERVERURL": f"http://{NIM_HOST}:1977/v1",
        "APP_VECTORSTORE_URL": f"http://{NIM_HOST}:19530",
        "COLLECTION_NAME": "knowledge_base",
        
        # Helper cho Config Wizard
        "APP_LLM_SERVERURL": f"http://{NIM_HOST}:8999/v1",
        
        # LangChain Agent (Sửa lỗi 403)
        "NVIDIA_BASE_URL": f"http://{NIM_HOST}:8999/v1",
        
        # Dummy Key (only if not already set)
        # Will be overridden in on_startup if set in extension.toml
        "NVIDIA_API_KEY": os.environ.get("NVIDIA_API_KEY", "nvapi-local-dummy-key-for-validation")
    }
    
    for key, value in env_vars.items():
        os.environ[key] = value

    # 2. Tìm và Set File Config (Quan trọng nhất)
    # Dùng đường dẫn tương đối từ file hiện tại để tìm file config chính xác
    if not os.environ.get("APP_CONFIG_FILE"):
        try:
            # File extension.py nằm ở: <root>/omni/ai/langchain/agent/rag/extension.py
            # Config nằm ở:          <root>/data/default_config.yaml
            # Cần đi ngược lên 6 cấp thư mục để chắc chắn (hoặc tìm data/)
            
            current_dir = os.path.dirname(os.path.abspath(__file__))
            
            # Tìm ngược lên các thư mục cha cho đến khi thấy folder 'data'
            root_path = current_dir
            found_config = None
            
            for _ in range(6): # Duyệt ngược lên tối đa 6 cấp
                candidate = os.path.join(root_path, "data", "default_config.yaml")
                if os.path.exists(candidate):
                    found_config = candidate
                    break
                # Thử check ngay tại root (trường hợp dev environment)
                candidate_root = os.path.join(root_path, "default_config.yaml")
                if os.path.exists(candidate_root):
                    found_config = candidate_root
                    break
                
                parent = os.path.dirname(root_path)
                if parent == root_path: break # Đã đến gốc ổ đĩa
                root_path = parent
            
            if found_config:
                os.environ["APP_CONFIG_FILE"] = found_config
            else:
                # Fallback: Tạo file tạm nếu không tìm thấy
                temp_config = os.path.join(tempfile.gettempdir(), "rag_temp_fallback.yaml")
                with open(temp_config, "w") as f:
                    f.write('vector_store:\n  name: "milvus"\n')
                os.environ["APP_CONFIG_FILE"] = temp_config
                
        except Exception as e:
            pass  # Silent fail - config will use defaults

# Gọi hàm setup ngay lập tức!
_setup_environment_immediately()


# --- PHẦN 2: IMPORT CÁC MODULE KHÁC ---

# CRITICAL: Add nvidia_rag and observability to Python path
import importlib.util
import site

# Add site-packages to sys.path
site_packages_paths = site.getsitepackages()
for sp_path in site_packages_paths:
    if sp_path not in sys.path:
        sys.path.insert(0, sp_path)

# Add nvidia_rag and observability folders to sys.path
# These folders are in the extension root directory
try:
    # Calculate extension root: go up 6 levels from extension.py
    # extension.py is at: <root>/omni/ai/langchain/agent/rag/extension.py
    # extension_root should be: <root> (omni.ai.langchain.agent.rag)
    # Levels: rag -> agent -> langchain -> ai -> omni -> <root>
    current_file = os.path.abspath(__file__)
    extension_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(current_file))))))
    nvidia_rag_path = os.path.join(extension_root, "nvidia_rag")
    observability_path = os.path.join(extension_root, "observability")
    
    # CRITICAL: Add extension_root to sys.path FIRST, before any imports
    if os.path.exists(nvidia_rag_path):
        if extension_root not in sys.path:
            sys.path.insert(0, extension_root)  # Add parent so both nvidia_rag/ and observability/ can be imported
        
        # CRITICAL: Create observability stub modules FIRST, before any imports
        # This prevents import errors when nvidia_rag tries to import observability
        def _create_observability_stubs():
            """Create stub modules for observability to prevent import errors."""
            try:
                import types
                # Only create if not already in sys.modules
                if 'observability' not in sys.modules:
                    observability_module = types.ModuleType('observability')
                    # Make it a package by adding __path__ attribute
                    observability_module.__path__ = []
                    sys.modules['observability'] = observability_module
                
                if 'observability.otel_metrics' not in sys.modules:
                    otel_metrics_module = types.ModuleType('observability.otel_metrics')
                    class OtelMetricsStub:
                        def __init__(self, *args, **kwargs):
                            pass
                        def __getattr__(self, name):
                            return lambda *args, **kwargs: None
                    otel_metrics_module.OtelMetrics = OtelMetricsStub
                    sys.modules['observability.otel_metrics'] = otel_metrics_module
                
                if 'observability.langchain_instrumentor' not in sys.modules:
                    langchain_instrumentor_module = types.ModuleType('observability.langchain_instrumentor')
                    class LangchainInstrumentorStub:
                        def __init__(self, *args, **kwargs):
                            pass
                        def __getattr__(self, name):
                            return lambda *args, **kwargs: None
                    langchain_instrumentor_module.LangchainInstrumentor = LangchainInstrumentorStub
                    sys.modules['observability.langchain_instrumentor'] = langchain_instrumentor_module
                
                return True
            except Exception as stub_e:
                return False
        
        # Create stubs first as fallback
        _create_observability_stubs()
        
        # Now try to import real observability if path exists
        if os.path.exists(observability_path):
            # Try to import observability early to ensure it's available
            try:
                # Remove stubs first to allow real import
                if 'observability.otel_metrics' in sys.modules:
                    del sys.modules['observability.otel_metrics']
                if 'observability.langchain_instrumentor' in sys.modules:
                    del sys.modules['observability.langchain_instrumentor']
                
                import observability.otel_metrics
                import observability.langchain_instrumentor
            except (ImportError, ModuleNotFoundError):
                # Re-create stubs if real import failed
                _create_observability_stubs()
except Exception as e:
    pass  # Silent fail - will use stubs

logger = logging.getLogger(__name__)

# Suppress unwanted logs
def _suppress_logs():
    """Suppress verbose logs from nvidia_rag, ogn_registration, and warnings."""
    import warnings
    
    # Suppress pydantic warnings
    warnings.filterwarnings("ignore", message=".*shadows an attribute in parent.*")
    warnings.filterwarnings("ignore", message=".*Field name.*shadows.*")
    warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")
    
    # Suppress langchain warnings
    warnings.filterwarnings("ignore", message=".*Default model is set as.*")
    warnings.filterwarnings("ignore", category=UserWarning, module="langchain_nvidia_ai_endpoints")
    
    # Set log levels for nvidia_rag modules
    logging.getLogger("nvidia_rag").setLevel(logging.WARNING)
    logging.getLogger("nvidia_rag.utils.llm").setLevel(logging.WARNING)
    logging.getLogger("nvidia_rag.utils.embedding").setLevel(logging.WARNING)
    logging.getLogger("nvidia_rag.utils.reranker").setLevel(logging.WARNING)
    logging.getLogger("nvidia_rag.rag_server.main").setLevel(logging.WARNING)
    logging.getLogger("nvidia_rag.ingestor_server.task_handler").setLevel(logging.WARNING)
    logging.getLogger("nvidia_rag.utils.minio_operator").setLevel(logging.WARNING)
    
    # Set log levels for ogn_registration
    logging.getLogger("ogn_registration").setLevel(logging.WARNING)
    
    # Set log level for aiq_register
    logging.getLogger("omni.ai.langchain.agent.rag.aiq_register").setLevel(logging.WARNING)

# Call immediately when module is imported
_suppress_logs()

class RAGExtension(omni.ext.IExt):
    """Extension for NVIDIA RAG Agent integration."""

    def on_startup(self, ext_id: str):
        """Called when the extension is loaded."""
        global _extension_instance
        _extension_instance = self  # Store instance globally
        self._current_selected_collections: List[str] = []
        
        # Read API key from extension.toml and set to environment variable
        try:
            import carb.settings
            settings = carb.settings.get_settings()
            api_key = settings.get(f"exts/{ext_id}/nvidia_api_key")
            if api_key and api_key.strip():
                os.environ["NVIDIA_API_KEY"] = api_key.strip()
        except Exception as e:
            pass  # Silent fail

        try:
            # Re-inject site-packages just in case
            import site
            site_packages_paths = site.getsitepackages()
            for sp_path in site_packages_paths:
                if sp_path not in sys.path:
                    sys.path.insert(0, sp_path)

            # Bây giờ mới import module RAG
            from .rag_ingestor import RAGIngestorTool
            from .rag_search import RAGSearchTool
            from .rag_network_node import RAGNetworkNode, RAGGenNode
            from .rag_chat_agent import RAGChatAgent, RAGChatNode
            
            # Register Nodes
            get_node_factory().register(RAGGenNode, name="RAGGenNode", hidden=True)
            get_node_factory().register(RAGNetworkNode, name="RAG", hidden=True)
            get_node_factory().register(RAGChatNode, name="RAGChatNode", hidden=True)
            
            get_node_factory().register(
                RAGChatAgent, 
                name="RAG Chat",
                hidden=False,
                independent_agent=True,
                uses_chat_usd_tools=False,
                backend="nvidia_rag"
            )
            
            self._ingestor_tool = RAGIngestorTool
            self._search_tool = RAGSearchTool
            
            self._window = None
            self._rag_chat_agent_instance = None  # Reference to active RAG Chat Agent instance
            
            self._register_ui()
            self._register_with_aiq()
            
        except Exception as e:
            print(f"[RAG EXTENSION] FAILED TO START: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()

    def _register_ui(self):
        self._menu_entry = []
        try:
            from .ui.rag_window import RAGWindow
            self._menu_entry = [
                omni.kit.menu.utils.MenuItemDescription(
                    name="RAG Manager",
                    ticked=True,
                    ticked_fn=self._is_visible,
                    onclick_fn=self._toggle_window,
                )
            ]
            omni.kit.menu.utils.add_menu_items(self._menu_entry, "Window")
            omni.kit.menu.utils.refresh_menu_items("Window")
        except Exception as e:
            logger.error(f"Failed to register UI: {e}")
    
    def _show_window(self):
        if self._window is None:
            from .ui.rag_window import RAGWindow
            self._window = RAGWindow()
            self._window.set_visibility_changed_fn(self._on_visibility_changed)
        self._window.visible = True
    
    def _toggle_window(self):
        if self._window is None or not self._window.visible:
            self._show_window()
        else:
            self._window.visible = False
    
    def _is_visible(self):
        return self._window is not None and self._window.visible
    
    def _on_visibility_changed(self, visible):
        omni.kit.menu.utils.refresh_menu_items("Window")
    
    def set_rag_chat_agent(self, agent_instance):
        """Set the active RAG Chat Agent instance for collection selection."""
        self._rag_chat_agent_instance = agent_instance
        if self._current_selected_collections:
            try:
                agent_instance.set_selected_collections(self._current_selected_collections)
            except Exception as e:
                logger.debug(f"Failed to sync collections to new agent: {e}")
    
    def get_rag_chat_agent(self):
        """Get the active RAG Chat Agent instance."""
        return self._rag_chat_agent_instance
    
    def set_selected_collections(self, collection_names: List[str]):
        """Set selected collections for RAG Chat Agent.
        
        Args:
            collection_names: List of collection names to use
        """
        self._current_selected_collections = collection_names.copy() if collection_names else []
        if self._rag_chat_agent_instance:
            self._rag_chat_agent_instance.set_selected_collections(self._current_selected_collections)
    
    def set_selected_collection(self, collection_name: Optional[str]):
        """Set a single selected collection (backward compatibility).
        
        Args:
            collection_name: Name of the collection to use, or None to clear selection
        """
        if collection_name:
            self.set_selected_collections([collection_name])
        else:
            self.set_selected_collections([])
    
    def _register_with_aiq(self):
        try:
            from .aiq_register import rag_agent_function
        except:
            pass

    def on_shutdown(self):
        try:
            from .rag_network_node import RAGNetworkNode, RAGGenNode
            from .rag_chat_agent import RAGChatAgent, RAGChatNode
            get_node_factory().unregister(RAGGenNode)
            get_node_factory().unregister(RAGNetworkNode)
            get_node_factory().unregister(RAGChatNode)
            get_node_factory().unregister(RAGChatAgent)
            if hasattr(self, '_menu_entry') and self._menu_entry:
                omni.kit.menu.utils.remove_menu_items(self._menu_entry, "Window")
            if self._window is not None:
                self._window.destroy()
                self._window = None
        except Exception as e:
            pass