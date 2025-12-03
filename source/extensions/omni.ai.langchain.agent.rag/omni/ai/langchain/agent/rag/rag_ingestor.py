"""
RAG Ingestor - Document ingestion and management tool.

This module wraps nvidia_rag ingestor functionality as a LangChain tool
that can be used by ChatUSD and other agents.
"""

import logging
from typing import Any, Dict, List, Optional, Type
from pydantic import BaseModel, Field
from langchain_core.tools import BaseTool

logger = logging.getLogger(__name__)

# Import pymilvus at module level - use whatever version is available
# Do NOT reload or manipulate sys.path - this causes more problems than it solves
# The pymilvus from pip_aiq_prebundle (2.5.6) has all required functionality
_pymilvus_model_available = False
try:
    import pymilvus
    _pymilvus_model_available = True
except Exception as e:
    import sys
    try:
        print(f"[RAG INGESTOR]  FAILED to import pymilvus: {e}", file=sys.stderr)
    except:
        pass


class RAGIngestorInput(BaseModel):
    """Input schema for RAG Ingestor tool."""
    
    action: str = Field(
        description="Action to perform: 'upload', 'list', 'delete', 'create_collection', 'list_collections', 'delete_collection'"
    )
    filepaths: Optional[List[str]] = Field(
        default=None,
        description="List of file paths to upload (for 'upload' action)"
    )
    collection_name: Optional[str] = Field(
        default=None,
        description="Collection name in vector database"
    )
    document_names: Optional[List[str]] = Field(
        default=None,
        description="Document names to delete (for 'delete' action)"
    )
    blocking: bool = Field(
        default=False,
        description="Whether to wait for ingestion to complete"
    )
    generate_summary: bool = Field(
        default=False,
        description="Whether to generate document summaries"
    )


class RAGIngestorTool(BaseTool):
    """
    Tool for managing documents in the RAG knowledge base.
    
    This tool provides access to nvidia_rag ingestor functionality including:
    - Upload documents to vector database
    - List documents in a collection
    - Delete documents from a collection
    - Create and manage collections
    - Generate document summaries
    
    Examples:
        # Upload documents
        tool.invoke({
            "action": "upload",
            "filepaths": ["/path/to/doc1.pdf", "/path/to/doc2.txt"],
            "collection_name": "my_docs",
            "blocking": True
        })
        
        # List documents in collection
        tool.invoke({
            "action": "list",
            "collection_name": "my_docs"
        })
        
        # Delete documents
        tool.invoke({
            "action": "delete",
            "collection_name": "my_docs",
            "document_names": ["doc1.pdf", "doc2.txt"]
        })
        
        # Create collection
        tool.invoke({
            "action": "create_collection",
            "collection_name": "new_collection"
        })
    """
    
    name: str = "RAGIngestor"
    description: str = (
        "Manage documents in the RAG knowledge base. "
        "Upload documents, list documents, delete documents, and manage collections."
    )
    args_schema: Type[BaseModel] = RAGIngestorInput
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._ingestor = None
        self._init_ingestor()
    
    def _init_ingestor(self):
        """Initialize the nvidia_rag ingestor."""
        try:
            # Ensure pymilvus.model is imported before importing nvidia_rag
            # This is critical because nv_ingest_client imports pymilvus.model at module level
            if not _pymilvus_model_available:
                try:
                    # Ensure site-packages is in sys.path before reloading
                    import sys
                    import os
                    import site
                    
                    # Add site-packages to sys.path if not already there
                    site_packages_paths = site.getsitepackages()
                    for sp_path in site_packages_paths:
                        if sp_path not in sys.path:
                            sys.path.insert(0, sp_path)
                    
                    # Find site-packages from sys.path
                    python_lib_path = None
                    for path in sys.path:
                        normalized = os.path.normpath(os.path.abspath(path))
                        if "python" in normalized.lower() and "lib" in normalized.lower():
                            if normalized.lower().endswith("site-packages"):
                                python_lib_path = normalized
                                break
                            elif normalized.lower().endswith("lib"):
                                potential_site_packages = os.path.join(normalized, "site-packages")
                                if os.path.exists(potential_site_packages):
                                    python_lib_path = potential_site_packages
                                    break
                    
                    # Add site-packages at position 0 if found
                    if python_lib_path:
                        normalized_path = os.path.normpath(os.path.abspath(python_lib_path))
                        path_lower = normalized_path.lower()
                        for i, p in enumerate(sys.path[:]):
                            if os.path.normpath(os.path.abspath(p)).lower() == path_lower:
                                sys.path.pop(i)
                                break
                        sys.path.insert(0, normalized_path)
                    
                    # Force reload pymilvus if it was imported from wrong location
                    if 'pymilvus' in sys.modules:
                        pymilvus_location = sys.modules['pymilvus'].__file__ if hasattr(sys.modules['pymilvus'], '__file__') else ''
                        if 'pip_aiq_prebundle' in pymilvus_location.lower():
                            # CRITICAL: Temporarily remove pip_aiq_prebundle paths from sys.path
                            # to prevent Python from finding pymilvus there again
                            # Find the parent directory containing pip_aiq_prebundle
                            pip_aiq_parent = None
                            if 'pip_aiq_prebundle' in pymilvus_location.lower():
                                # Extract parent directory: e:/kit-usd-agents/_build/.../pip_aiq_prebundle -> e:/kit-usd-agents/_build/.../omni.ai.langchain.aiq
                                parts = pymilvus_location.replace('\\', '/').split('/')
                                for i, part in enumerate(parts):
                                    if 'pip_aiq_prebundle' in part.lower():
                                        if i > 0:
                                            pip_aiq_parent = '/'.join(parts[:i])
                                            break
                            
                            paths_to_remove = []
                            for i, p in enumerate(sys.path[:]):
                                try:
                                    normalized_p = os.path.normpath(os.path.abspath(p)).replace('\\', '/').lower()
                                    # Remove if it contains pip_aiq_prebundle
                                    if 'pip_aiq_prebundle' in normalized_p:
                                        paths_to_remove.append((i, p))
                                    # Also remove if it's a parent directory that contains pip_aiq_prebundle
                                    elif pip_aiq_parent:
                                        normalized_parent = pip_aiq_parent.replace('\\', '/').lower()
                                        # Check if this path is the parent or contains the parent
                                        if normalized_p == normalized_parent or normalized_parent.startswith(normalized_p + '/'):
                                            paths_to_remove.append((i, p))
                                except:
                                    pass
                            
                            # Remove paths in reverse order to maintain indices
                            if paths_to_remove:
                                for i, p in reversed(paths_to_remove):
                                    sys.path.pop(i)
                                    try:
                                        print(f"[RAG INGESTOR] Temporarily removed from sys.path: {p}", file=sys.stderr)
                                    except:
                                        pass
                            else:
                                try:
                                    print(f"[RAG INGESTOR] WARNING: No pip_aiq_prebundle paths found in sys.path to remove", file=sys.stderr)
                                    print(f"[RAG INGESTOR] sys.path contains: {sys.path[:20]}", file=sys.stderr)
                                except:
                                    pass
                            
                            # Remove all pymilvus-related modules
                            modules_to_remove = [k for k in list(sys.modules.keys()) if k.startswith('pymilvus')]
                            for mod_name in modules_to_remove:
                                del sys.modules[mod_name]
                            logger.info(f"Reloaded pymilvus in _init_ingestor (was: {pymilvus_location})")
                    
                    import pymilvus
                    # Verify pymilvus is from correct location
                    pymilvus_location_after = pymilvus.__file__ if hasattr(pymilvus, '__file__') else ''
                    if 'pip_aiq_prebundle' in pymilvus_location_after.lower():
                        logger.warning(f"pymilvus still from wrong location after reload: {pymilvus_location_after}")
                        # FORCE RELOAD AGAIN - aiq extension may have loaded after our initial reload
                        try:
                            print("[RAG INGESTOR] FORCE RELOADING pymilvus again in _init_ingestor", file=sys.stderr)
                            import importlib.util
                            modules_to_remove = [k for k in list(sys.modules.keys()) if k.startswith('pymilvus')]
                            for mod_name in modules_to_remove:
                                del sys.modules[mod_name]

                            correct_pymilvus_path = None
                            for path in sys.path:
                                if 'site-packages' in path:
                                    candidate_path = os.path.join(path, 'pymilvus', '__init__.py')
                                    if os.path.exists(candidate_path):
                                        correct_pymilvus_path = candidate_path
                                        break

                            if correct_pymilvus_path:
                                spec = importlib.util.spec_from_file_location("pymilvus", correct_pymilvus_path)
                                if spec and spec.loader:
                                    pymilvus_module = importlib.util.module_from_spec(spec)
                                    sys.modules["pymilvus"] = pymilvus_module
                                    spec.loader.exec_module(pymilvus_module)
                                    print(f"[RAG INGESTOR] SUCCESS: Force reloaded pymilvus from: {correct_pymilvus_path}", file=sys.stderr)
                        except Exception as reload_e:
                            print(f"[RAG INGESTOR] ERROR: Failed to force reload pymilvus: {reload_e}", file=sys.stderr)
                    else:
                        logger.info(f"pymilvus loaded from correct location: {pymilvus_location_after}")

                    import pymilvus.model
                    logger.info("Successfully imported pymilvus.model in _init_ingestor")
                except ImportError as e:
                    logger.error(f"Failed to import pymilvus.model in _init_ingestor: {e}")
                    raise  # Re-raise to be caught by outer try-except
            
            from nvidia_rag.ingestor_server.main import NvidiaRAGIngestor
            from nvidia_rag.ingestor_server.main import SERVER_MODE

            self._ingestor = NvidiaRAGIngestor(mode=SERVER_MODE)
            logger.info("RAG Ingestor initialized successfully")

            # Try to apply nvidia_rag settings now that it's successfully imported
            try:
                self._apply_nvidia_rag_settings()
            except Exception as settings_error:
                logger.warning(f"Could not apply nvidia_rag settings: {settings_error}")
                logger.warning("RAG Ingestor will use default settings")
            
        except ImportError as e:
            logger.error(f"Failed to import nvidia_rag: {e}")

            self._ingestor = None
        except Exception as e:
            logger.error(f"Failed to initialize RAG Ingestor: {e}")
            self._ingestor = None

    def _apply_nvidia_rag_settings(self):
        """Apply extension settings to nvidia_rag configuration."""
        try:
            import carb
            from nvidia_rag.utils.common import get_config
            import os

            settings = carb.settings.get_settings()
            ext_id = "omni.ai.langchain.agent.rag"

            # Get endpoint settings from extension.toml
            llm_endpoint = settings.get(f"exts/{ext_id}/llm_endpoint")
            embedding_endpoint = settings.get(f"exts/{ext_id}/embedding_endpoint")
            reranker_endpoint = settings.get(f"exts/{ext_id}/reranker_endpoint")
            vlm_endpoint = settings.get(f"exts/{ext_id}/vlm_endpoint")
            vdb_endpoint = settings.get(f"exts/{ext_id}/vdb_endpoint")
            default_collection = settings.get(f"exts/{ext_id}/default_collection")

            # Get nvidia_rag config
            config = get_config()

            # Apply settings
            if llm_endpoint and not os.environ.get("LLM_SERVERURL"):
                os.environ["LLM_SERVERURL"] = llm_endpoint
                config.llm.server_url = llm_endpoint

            if embedding_endpoint and not os.environ.get("APP_EMBEDDINGS_SERVERURL"):
                os.environ["APP_EMBEDDINGS_SERVERURL"] = embedding_endpoint
                config.embeddings.server_url = embedding_endpoint

            if reranker_endpoint and not os.environ.get("APP_RANKING_SERVERURL"):
                os.environ["APP_RANKING_SERVERURL"] = reranker_endpoint
                config.ranking.server_url = reranker_endpoint

            if vlm_endpoint and not os.environ.get("APP_VLM_SERVERURL"):
                os.environ["APP_VLM_SERVERURL"] = vlm_endpoint

            if vdb_endpoint and not os.environ.get("APP_VECTORSTORE_URL"):
                os.environ["APP_VECTORSTORE_URL"] = vdb_endpoint
                config.vector_store.url = vdb_endpoint

            if default_collection and not os.environ.get("COLLECTION_NAME"):
                os.environ["COLLECTION_NAME"] = default_collection
                config.vector_store.default_collection_name = default_collection

            logger.info("Successfully applied nvidia_rag settings from extension.toml")

        except Exception as e:
            logger.warning(f"Failed to apply nvidia_rag settings: {e}")
            raise

    def _run(
        self,
        action: str,
        filepaths: Optional[List[str]] = None,
        collection_name: Optional[str] = None,
        document_names: Optional[List[str]] = None,
        blocking: bool = False,
        generate_summary: bool = False,
    ) -> str:
        """Execute RAG ingestor action."""
        
        if self._ingestor is None:
            return "Error: RAG Ingestor not initialized. Please ensure nvidia_rag is installed."
        
        try:
            if action == "upload":
                return self._upload_documents(
                    filepaths=filepaths,
                    collection_name=collection_name,
                    blocking=blocking,
                    generate_summary=generate_summary
                )
            
            elif action == "list":
                return self._list_documents(collection_name=collection_name)
            
            elif action == "delete":
                return self._delete_documents(
                    collection_name=collection_name,
                    document_names=document_names
                )
            
            elif action == "create_collection":
                return self._create_collection(collection_name=collection_name)
            
            elif action == "list_collections":
                return self._list_collections()
            
            elif action == "delete_collection":
                return self._delete_collection(collection_name=collection_name)
            
            else:
                return f"Error: Unknown action '{action}'. Valid actions: upload, list, delete, create_collection, list_collections, delete_collection"
        
        except Exception as e:
            logger.error(f"RAG Ingestor action '{action}' failed: {e}")
            return f"Error: {str(e)}"
    
    async def _arun(self, *args, **kwargs) -> str:
        """Async version of _run."""
        return self._run(*args, **kwargs)
    
    def _upload_documents(
        self,
        filepaths: List[str],
        collection_name: str,
        blocking: bool,
        generate_summary: bool
    ) -> str:
        """Upload documents to vector database."""
        
        if not filepaths:
            return "Error: No files provided for upload"
        
        if not collection_name:
            return "Error: Collection name is required for upload"
        
        logger.info(f"Uploading {len(filepaths)} documents to collection '{collection_name}'...")
        
        try:
            import asyncio
            
            # Use asyncio to run the async upload method
            result = asyncio.run(
                self._ingestor.upload_documents(
                    filepaths=filepaths,
                    collection_name=collection_name,
                    blocking=blocking,
                    generate_summary=generate_summary
                )
            )
            
            # Format response
            total = result.get("total_documents", 0)
            uploaded = len(result.get("documents", []))
            failed = len(result.get("failed_documents", []))
            
            response = f"Upload completed: {uploaded}/{total} documents uploaded successfully"
            
            if failed > 0:
                response += f"\n {failed} documents failed:"
                for doc in result.get("failed_documents", []):
                    response += f"\n  - {doc.get('document_name')}: {doc.get('error_message')}"
            
            if not blocking and "task_id" in result:
                response += f"\nTask ID: {result['task_id']}"
            
            return response
            
        except Exception as e:
            logger.error(f"Document upload failed: {e}")
            return f"Error uploading documents: {str(e)}"
    
    def _list_documents(self, collection_name: str) -> str:
        """List documents in a collection."""
        
        if not collection_name:
            return "Error: Collection name is required"
        
        try:
            result = self._ingestor.get_documents(collection_name=collection_name)
            
            documents = result.get("documents", [])
            total = result.get("total_documents", 0)
            
            if total == 0:
                return f"Collection '{collection_name}' is empty"
            
            response = f"Collection '{collection_name}' contains {total} documents:\n"
            for idx, doc in enumerate(documents, 1):
                name = doc.get("document_name", "Unknown")
                metadata = doc.get("metadata", {})
                response += f"\n{idx}. {name}"
                if metadata:
                    response += f" (metadata: {len(metadata)} fields)"
            
            return response
            
        except Exception as e:
            logger.error(f"Failed to list documents: {e}")
            return f"Error listing documents: {str(e)}"
    
    def _delete_documents(
        self,
        collection_name: str,
        document_names: List[str],
        include_upload_path: bool = False
    ) -> str:
        """Delete documents from a collection."""
        
        if not collection_name:
            return "Error: Collection name is required"
        
        if not document_names:
            return "Error: No document names provided for deletion"
        
        try:
            result = self._ingestor.delete_documents(
                document_names=document_names,
                collection_name=collection_name,
                include_upload_path=include_upload_path
            )
            
            total = result.get("total_documents", 0)
            
            if total > 0:
                return f"Successfully deleted {total} documents from collection '{collection_name}'"
            else:
                return f"No documents were deleted from collection '{collection_name}'"
            
        except Exception as e:
            logger.error(f"Failed to delete documents: {e}")
            return f"Error deleting documents: {str(e)}"
    
    def _create_collection(self, collection_name: str) -> str:
        """Create a new collection."""
        
        if not collection_name:
            return "Error: Collection name is required"
        
        try:
            result = self._ingestor.create_collection(collection_name=collection_name)
            
            message = result.get("message", "")
            return f"{message}"
            
        except Exception as e:
            logger.error(f"Failed to create collection: {e}")
            return f"Error creating collection: {str(e)}"
    
    def _list_collections(self) -> str:
        """List all collections."""
        
        try:
            result = self._ingestor.get_collections()
            
            collections = result.get("collections", [])
            total = result.get("total_collections", 0)
            
            if total == 0:
                return "No collections found in vector database"
            
            response = f"Found {total} collections:\n"
            for idx, coll in enumerate(collections, 1):
                name = coll.get("collection_name", "Unknown")
                num_entities = coll.get("num_entities", 0)
                response += f"\n{idx}. {name} ({num_entities} documents)"
            
            return response
            
        except Exception as e:
            logger.error(f"Failed to list collections: {e}")
            return f"Error listing collections: {str(e)}"
    
    def _delete_collection(self, collection_name: str) -> str:
        """Delete a collection."""
        
        if not collection_name:
            return "Error: Collection name is required"
        
        try:
            result = self._ingestor.delete_collections(collection_names=[collection_name])
            
            # Check both possible response formats
            deleted = result.get("deleted_collections", result.get("successful", []))
            failed = result.get("failed_collections", result.get("failed", []))
            
            if collection_name in deleted:
                return f"Successfully deleted collection '{collection_name}'"
            elif len(deleted) > 0:
                # If any collection was deleted successfully, consider it success
                return f"Successfully deleted collection '{collection_name}'"
            elif failed:
                error_msg = failed[0].get("error_message", "Unknown error") if isinstance(failed[0], dict) else str(failed[0])
                return f"Error deleting collection '{collection_name}': {error_msg}"
            elif result.get("total_success", 0) > 0:
                # Check total_success count
                return f"Successfully deleted collection '{collection_name}'"
            else:
                return f"Collection '{collection_name}' was not found or could not be deleted"
            
        except Exception as e:
            logger.error(f"Failed to delete collection: {e}")
            return f"Error deleting collection: {str(e)}"

