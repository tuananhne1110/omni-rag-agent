"""
RAG Management Window - Enhanced UI for document and collection management.
"""

import asyncio
import logging
import os
from typing import Dict, List, Optional

import omni.kit.app
import omni.kit.window.filepicker as filepicker
import omni.ui as ui

logger = logging.getLogger(__name__)


class RAGWindow(ui.Window):
    """Enhanced Window for managing RAG documents and collections."""
    
    WINDOW_WIDTH = 1000
    WINDOW_HEIGHT = 700
    
    def __init__(self, window_name="RAG Manager", width=None, height=None):
        super().__init__(
            window_name, 
            width=width or self.WINDOW_WIDTH, 
            height=height or self.WINDOW_HEIGHT
        )
        
        self._ingestor_tool = None
        self._search_tool = None
        self._collections = []
        self._documents = []  # List of document names
        self._document_map = {}  # Map display name -> actual document_name from API
        self._document_source_map = {}  # Map document_name -> source path for deletion
        self._selected_collections = []  # Changed to list for multi-select
        self._selected_documents = set()
        self._collection_checkboxes = {}  # Map collection name -> CheckBox
        self._refresh_collections_task = None
        self._refresh_documents_task = None
        
        # UI Elements
        self._collection_buttons = []
        self._document_checkboxes = {}
        
        # Upload progress tracking
        self._upload_in_progress = False
        self._upload_progress_value = 0.0
        self._upload_progress_label = None
        self._progress_bar = None
        
        self.frame.set_build_fn(self._build_ui)
        self._pending_select_task = None
        
    def _build_ui(self):
        """Build the enhanced UI components."""
        try:
            from ..rag_ingestor import RAGIngestorTool
            from ..rag_search import RAGSearchTool
            
            self._ingestor_tool = RAGIngestorTool()
            self._search_tool = RAGSearchTool()
        except Exception as e:
            logger.error(f"Failed to initialize RAG tools: {e}")
            with self.frame:
                with ui.VStack():
                    ui.Label(
                        " Error: Failed to initialize RAG tools",
                        style={"font_size": 18, "color": 0xFFFF6B6B}
                    )
                    ui.Label("Please ensure nvidia_rag is installed.")
            return
        
        try:
            with self.frame:
                with ui.VStack(spacing=8, style={"margin": 5}):
                    # Header Section
                    self._build_header()
                    
                    ui.Separator(height=2, style={"color": 0xFF404040})
                    
                    # Main Content Area
                    with ui.HStack(spacing=10, height=ui.Fraction(1)):
                        # Left Panel: Collections (30%)
                        self._build_collections_panel()
                        
                        ui.Separator(width=2, style={"color": 0xFF404040})
                        
                        # Right Panel: Documents (70%)
                        self._build_documents_panel()
                    
                    # Footer: Status Bar
                    ui.Separator(height=2, style={"color": 0xFF404040})
                    self._build_footer()
                
            # Load initial data
            self._refresh_collections()
        except Exception as e:
            logger.error(f"Failed to build RAG Manager UI: {e}", exc_info=True)
            with self.frame:
                with ui.VStack():
                    ui.Label(
                        f" Error: Failed to build UI: {str(e)}",
                        style={"font_size": 18, "color": 0xFFFF6B6B}
                    )
    
    def _build_header(self):
        """Build the header section."""
        with ui.HStack(height=50):
            # Title
            with ui.VStack(width=0):
                ui.Spacer(height=5)
                ui.Label(
                    "NVIDIA RAG Manager",   
                    style={"font_size": 22, "color": 0xFF76B900}
                )
                ui.Label(
                    "Manage your document collections and embeddings",
                    style={"font_size": 12, "color": 0xFF888888}
                )
            
            ui.Spacer()
            
            # Action Buttons
            with ui.HStack(spacing=8, width=0):
                ui.Button(
                    "Refresh All",
                    width=120,
                    height=35,
                    clicked_fn=self._refresh_all,
                    style={"background_color": 0xFF2D5C2E}
                )
                ui.Button(
                    "Close",
                    width=100,
                    height=35,
                    clicked_fn=lambda: setattr(self, "visible", False),
                    style={"background_color": 0xFF5C2D2D}
                )
    
    def _build_collections_panel(self):
        """Build the collections panel with multi-select support."""
        with ui.VStack(width=ui.Fraction(0.3), spacing=5):
            # Collections Header
            with ui.HStack(height=40):
                ui.Label(
                    "Collections",
                    style={"font_size": 16, "color": 0xFFFFFFFF}
                )
                ui.Spacer()
                self._collection_count_label = ui.Label(
                    "0",
                    style={"font_size": 14, "color": 0xFF888888}
                )
            
            # Selected collections info
            with ui.VStack(height=30, spacing=2):
                ui.Label(
                    "Selected for RAG Chat:",
                    style={"font_size": 11, "color": 0xFF888888}
                )
                self._selected_collections_label = ui.Label(
                    "None",
                    style={"font_size": 10, "color": 0xFF00AA00}
                )
            
            # Collections List (ScrollingFrame)
            with ui.ScrollingFrame(
                height=ui.Fraction(1),
                style={"background_color": 0xFF1E1E1E, "border_radius": 5}
            ):
                self._collections_container = ui.VStack(spacing=2)
            
            # Collection Actions
            with ui.HStack(height=40, spacing=5):
                ui.Button(
                    "New",
                    clicked_fn=self._show_create_collection_dialog,
                    style={"background_color": 0xFF3B82F6}
                )
                ui.Button(
                    "Delete",
                    clicked_fn=self._delete_collection,
                    style={"background_color": 0xFFEF4444}
                )
    
    def _build_documents_panel(self):
        """Build the documents panel."""
        with ui.VStack(width=ui.Fraction(0.7), spacing=5):
            # Documents Header
            with ui.HStack(height=40):
                self._collection_title_label = ui.Label(
                    "Select collections",
                    style={"font_size": 16, "color": 0xFFFFFFFF}
                )
                ui.Spacer()
                self._document_count_label = ui.Label(
                    "0 documents",
                    style={"font_size": 14, "color": 0xFF888888}
                )
            
            # Search Bar
            with ui.HStack(height=35, spacing=5):
                ui.Label("Search:", width=60)
                self._search_field = ui.StringField(
                    height=0,
                    style={"background_color": 0xFF2D2D2D, "border_radius": 5}
                )
                self._search_field.model.add_value_changed_fn(self._filter_documents)
            
            # Documents List
            with ui.ScrollingFrame(
                height=ui.Fraction(1),
                style={"background_color": 0xFF1E1E1E, "border_radius": 5}
            ):
                self._documents_container = ui.VStack(spacing=2)
            
            # Upload Progress Bar (initially hidden)
            with ui.VStack(height=35, visible=False) as progress_container:
                self._progress_container = progress_container
                with ui.HStack(height=30, spacing=5):
                    ui.Label("Uploading...", width=100, style={"color": 0xFF76B900})
                    # Create progress bar with model for value updates
                    self._progress_model = ui.SimpleFloatModel(0.0)
                    self._progress_bar = ui.ProgressBar(
                        self._progress_model,
                        height=20,
                        style={"background_color": 0xFF2D2D2D}
                    )
                    self._upload_progress_label = ui.Label(
                        "0%",
                        width=50,
                        style={"color": 0xFF888888}
                    )
            
            # Document Actions
            with ui.HStack(height=45, spacing=5):
                ui.Button(
                    "Upload Files",
                    clicked_fn=self._upload_documents,
                    style={"background_color": 0xFF10B981},
                    height=40
                )
                ui.Button(
                    "Upload Folder",
                    clicked_fn=self._upload_folder,
                    style={"background_color": 0xFF059669},
                    height=40
                )
                ui.Spacer()
                ui.Button(
                    "Delete Selected",
                    clicked_fn=self._delete_selected_documents,
                    style={"background_color": 0xFFEF4444},
                    height=40
                )
    
    def _build_footer(self):
        """Build the footer status bar."""
        with ui.HStack(height=30, style={"background_color": 0xFF252525}):
            ui.Label("Status:", width=80, style={"color": 0xFF888888})
            self._status_label = ui.Label(
                "Ready",
                style={"color": 0xFF76B900}
            )
            ui.Spacer()
    
    def _refresh_all(self):
        """Refresh both collections and documents."""
        self._refresh_collections()
        if self._selected_collections:
            self._refresh_documents()
    
    def _refresh_collections(self):
        """Refresh the collections list asynchronously to avoid UI blocking."""
        if not self._ingestor_tool:
            return
        
        # Cancel previous task if still running
        if self._refresh_collections_task and not self._refresh_collections_task.done():
            self._refresh_collections_task.cancel()
        
        self._status_label.text = " Loading collections..."
        self._refresh_collections_task = asyncio.ensure_future(self._refresh_collections_async())

    async def _refresh_collections_async(self):
        loop = asyncio.get_event_loop()
        
        try:
            collections = await loop.run_in_executor(None, self._fetch_collections_data)
        except Exception as e:
            logger.error(f"Failed to refresh collections: {e}", exc_info=True)
            self._status_label.text = f" Error: {str(e)}"
            return
        
        # Ensure UI updates happen on the next frame
        try:
            await omni.kit.app.get_app().next_update_async()
        except Exception:
            await asyncio.sleep(0)
        
        self._collections = collections
        self._render_collections()
        self._collection_count_label.text = str(len(collections))
        self._status_label.text = f" Loaded {len(collections)} collections"
        
        # Update selected collections label
        if hasattr(self, '_selected_collections_label') and self._selected_collections_label:
            if self._selected_collections:
                display_text = ", ".join(self._selected_collections)
                if len(display_text) > 60:
                    display_text = display_text[:57] + "..."
            else:
                display_text = "None"
            self._selected_collections_label.text = display_text
    
    def _fetch_collections_data(self):
        """Fetch collection data in a background thread."""
        result = self._ingestor_tool.invoke({"action": "list_collections"})
        
        collections = []
        collection_names = []
        
        # Parse collection names from list_collections result
        for line in result.split("\n"):
            if "." in line and "(" in line:
                parts = line.split(".")
                if len(parts) > 1:
                    name_part = parts[1].strip().split("(")[0].strip()
                    if name_part:
                        collection_names.append(name_part)
        
        # Get actual document count for each collection
        for collection_name in collection_names:
            try:
                # Get actual document count from get_documents
                doc_result = self._ingestor_tool._ingestor.get_documents(
                    collection_name=collection_name
                )
                actual_count = doc_result.get("total_documents", 0)
                collections.append({"name": collection_name, "count": str(actual_count)})
            except Exception as e:
                # Fallback to parsing from list_collections if get_documents fails
                logger.debug(f"Could not get document count for {collection_name}: {e}")
                # Try to get count from original result
                for line in result.split("\n"):
                    if collection_name in line and "(" in line:
                        try:
                            doc_count = line.split("(")[1].split(")")[0].strip()
                            collections.append({"name": collection_name, "count": doc_count})
                            break
                        except:
                            collections.append({"name": collection_name, "count": "0"})
        
        return collections
    
    def _render_collections(self):
        """Render the collections list."""
        self._collections_container.clear()
        self._collection_buttons = []
        self._collection_checkboxes.clear()
        
        with self._collections_container:
            if not self._collections:
                with ui.HStack(height=100):
                    ui.Spacer()
                    with ui.VStack():
                        ui.Spacer()
                        ui.Label(
                            "No collections yet",
                            style={"font_size": 14, "color": 0xFF666666}
                        )
                        ui.Label(
                            "Create one to get started",
                            style={"font_size": 12, "color": 0xFF444444}
                        )
                        ui.Spacer()
                    ui.Spacer()
            else:
                for coll in self._collections:
                    self._create_collection_item(coll)
    
    def _create_collection_item(self, collection: Dict):
        """Create a collection item UI with checkbox for multi-select."""
        collection_name = collection["name"]
        is_selected = collection_name in self._selected_collections
        
        item_frame = ui.Frame(
            height=52,
            style={
                "background_color": 0xFF2D2D2D,
                "border_radius": 5,
                "margin": 2,
                "padding": 8,
            },
        )
        
        with item_frame:
            with ui.HStack(spacing=8):
                # CheckBox for multi-select with same style as document checkboxes
                checkbox = ui.CheckBox(
                    width=35,
                    height=35,
                    style={
                        "checked_color": 0xFFFFFFFF,  # Pure white checkmark - very bright
                        "unchecked_color": 0xFF666666,  # Darker gray when unchecked
                        "border_color": 0xFFE0E0E0,  # Bright light gray border
                        "background_color": 0xFF1A1A1A,  # Very dark background for contrast
                        "font_size": 18,  # Larger checkmark
                        "color": 0xFFFFFFFF,  # White color for checkmark
                    }
                )
                checkbox.model.set_value(is_selected)
                
                # Store checkbox reference
                self._collection_checkboxes[collection_name] = checkbox
                
                # Subscribe to checkbox changes
                checkbox.model.add_value_changed_fn(
                    lambda m, name=collection_name: self._on_collection_checkbox_changed(name, m.get_value_as_bool())
                )
                
                # Collection info
                with ui.VStack(spacing=2, width=0):
                    ui.Label(collection_name, style={"font_size": 13, "color": 0xFFE0E0E0})
                    ui.Label(
                        f"{collection['count']} documents",
                        style={"font_size": 11, "color": 0xFF888888},
                    )
        
        self._collection_buttons.append(item_frame)
    
    def _on_collection_checkbox_changed(self, collection_name: str, checked: bool):
        """Handle collection checkbox toggle for multi-select."""
        if checked:
            if collection_name not in self._selected_collections:
                self._selected_collections.append(collection_name)
        else:
            if collection_name in self._selected_collections:
                self._selected_collections.remove(collection_name)
        
        # Update selected collections label
        if self._selected_collections_label:
            if self._selected_collections:
                display_text = ", ".join(self._selected_collections)
                if len(display_text) > 60:
                    display_text = display_text[:57] + "..."
            else:
                display_text = "None"
            self._selected_collections_label.text = display_text
        
        # Update RAG Chat Agent with selected collections
        try:
            from ..extension import _extension_instance
            if _extension_instance:
                _extension_instance.set_selected_collections(self._selected_collections.copy())
        except Exception as e:
            logger.debug(f"Could not set collections for RAG Chat: {e}")
        
        # Refresh documents - always use the most recently selected collection
        if self._selected_collections:
            # Use the collection that was just toggled (most recent)
            target_collection = collection_name if checked else (self._selected_collections[0] if self._selected_collections else None)
            if target_collection:
                self._refresh_documents_for_collection(target_collection)
        else:
            # Clear documents if no collection selected
            self._documents = []
            self._render_documents()
            self._collection_title_label.text = "Select collections"
            self._document_count_label.text = "0 documents"
    
    
    def _refresh_documents(self):
        """Refresh documents for selected collections asynchronously."""
        if not self._ingestor_tool or not self._selected_collections:
            return
        
        # Use first selected collection for documents display
        primary_collection = self._selected_collections[0]
        self._refresh_documents_for_collection(primary_collection)
    
    def _refresh_documents_for_collection(self, collection_name: str):
        """Refresh documents for a specific collection."""
        if not self._ingestor_tool or not collection_name:
            return
        
        # Cancel any pending refresh for documents
        if self._refresh_documents_task and not self._refresh_documents_task.done():
            self._refresh_documents_task.cancel()
        
        self._status_label.text = f" Loading documents from {collection_name}..."
        self._refresh_documents_task = asyncio.ensure_future(
            self._refresh_documents_async(collection_name)
        )

    async def _refresh_documents_async(self, collection_name: str):
        loop = asyncio.get_event_loop()
        
        try:
            documents_data = await loop.run_in_executor(
                None, self._fetch_documents_data, collection_name
            )
        except Exception as e:
            logger.error(f"Failed to refresh documents: {e}", exc_info=True)
            if collection_name in self._selected_collections:
                self._status_label.text = f" Error: {str(e)}"
            return
        
        # If the user switched collections while we were fetching, ignore stale results
        # Check if this collection is still selected and is the one we want to display
        if collection_name not in self._selected_collections:
            return
        # Only update if this is the first selected collection (the one being displayed)
        if self._selected_collections and self._selected_collections[0] != collection_name:
            return
        
        try:
            await omni.kit.app.get_app().next_update_async()
        except Exception:
            await asyncio.sleep(0)
        
        self._document_map = documents_data["document_map"]
        self._document_source_map = documents_data["document_source_map"]
        self._documents = documents_data["document_names"]
        total = documents_data["total"]
        
        self._render_documents()
        self._document_count_label.text = f"{total} documents"
        self._status_label.text = f" Loaded {total} documents from {collection_name}"

    def _fetch_documents_data(self, collection_name: str):
        """Fetch documents and source paths in a background thread."""
        # Get documents directly from ingestor API to get accurate document_name
        result = self._ingestor_tool._ingestor.get_documents(
            collection_name=collection_name
        )
        
        documents = result.get("documents", [])
        total = result.get("total_documents", 0)
        
        document_names = []
        document_map = {}
        document_source_map = {}
        
        # Query source paths directly from vectorstore for accurate deletion
        source_map = {}
        try:
            vdb_op = getattr(self._ingestor_tool._ingestor, "vdb_op", None)
            
            if not vdb_op:
                try:
                    from nvidia_rag.utils.vdb import _get_vdb_op
                    from nvidia_rag.utils.common import get_config
                    
                    config = get_config()
                    vdb_op = _get_vdb_op(
                        vdb_endpoint=config.vector_store.url,
                        collection_name=collection_name,
                    )
                    logger.debug("[RAG Manager] Created new vdb_op for source path query")
                except Exception as e:
                    logger.warning(
                        f"Could not create vdb_op for source path query: {e}"
                    )
            
            if vdb_op and hasattr(vdb_op, "connection_alias") and vdb_op.connection_alias:
                from pymilvus import Collection
                
                try:
                    collection = Collection(collection_name, using=vdb_op.connection_alias)
                    
                    # Check if collection has 'source' field before querying
                    schema_fields = [field.name for field in collection.schema.fields]
                    output_fields = ["source"] if "source" in schema_fields else []
                    
                    if not output_fields:
                        logger.debug(f"Collection '{collection_name}' does not have 'source' field, skipping source path query")
                    else:
                        query_iterator = collection.query_iterator(
                            batch_size=1000, output_fields=output_fields, expr=""
                        )
                        
                        import os
                        
                        try:
                            milvus_data = query_iterator.next()
                            while milvus_data:
                                for item in milvus_data:
                                    source = item.get("source") if "source" in item else None
                                    source_path = None
                                    
                                    if isinstance(source, str):
                                        source_path = source
                                    elif isinstance(source, dict) and "source_name" in source:
                                        source_path = source["source_name"]
                                    
                                    if source_path:
                                        filename = os.path.basename(source_path)
                                        if filename:
                                            source_map[filename] = source_path
                                            filename_no_ext = os.path.splitext(filename)[0]
                                            if filename_no_ext and filename_no_ext != filename:
                                                source_map[filename_no_ext] = source_path
                                try:
                                    milvus_data = query_iterator.next()
                                except (StopIteration, AttributeError):
                                    break
                                if milvus_data is None:
                                    break
                        except Exception as e:
                            logger.debug(
                                f"Could not query source paths from collection '{collection_name}': {e}"
                            )
                except Exception as e:
                    logger.debug(
                        f"Could not access collection '{collection_name}' for source path query: {e}"
                    )
            else:
                logger.debug(
                    "VDB operator not available for source path query "
                    f"(vdb_op={vdb_op}, has_connection="
                    f"{bool(vdb_op and hasattr(vdb_op, 'connection_alias') and vdb_op.connection_alias)})"
                )
        except Exception as e:
            logger.warning(f"Could not get source paths from vectorstore: {e}", exc_info=True)
        
        import os
        
        for doc in documents:
            document_name = doc.get("document_name", "Unknown")
            document_names.append(document_name)
            document_map[document_name] = document_name
            
            source_path = source_map.get(document_name)
            if not source_path:
                doc_name_no_ext = os.path.splitext(document_name)[0]
                source_path = source_map.get(doc_name_no_ext)
            if not source_path:
                for filename, path in source_map.items():
                    if (
                        filename.lower() == document_name.lower()
                        or os.path.splitext(filename)[0].lower()
                        == os.path.splitext(document_name)[0].lower()
                    ):
                        source_path = path
                        break
            
            if source_path:
                document_source_map[document_name] = source_path
            logger.info(
                f"[RAG Manager] Found document: '{document_name}', "
                f"source: '{source_path if source_path else 'Not found'}' in collection '{collection_name}'"
            )
        
        return {
            "document_names": document_names,
            "document_map": document_map,
            "document_source_map": document_source_map,
            "total": total,
        }
    
    def _render_documents(self):
        """Render the documents list."""
        self._documents_container.clear()
        self._document_checkboxes = {}
        self._selected_documents.clear()
        
        with self._documents_container:
            if not self._documents:
                with ui.HStack(height=100):
                    ui.Spacer()
                    with ui.VStack():
                        ui.Spacer()
                        ui.Label(
                            "No documents in this collection",
                            style={"font_size": 14, "color": 0xFF666666}
                        )
                        ui.Label(
                            "Upload files to get started",
                            style={"font_size": 12, "color": 0xFF444444}
                        )
                        ui.Spacer()
                    ui.Spacer()
            else:
                for doc in self._documents:
                    self._create_document_item(doc)
    
    def _create_document_item(self, document: str):
        """Create a document item UI."""
        with ui.HStack(
            height=45,
            style={"background_color": 0xFF2D2D2D, "border_radius": 5, "margin": 2}
        ):
            # Checkbox with bold, bright checkmark style for better visibility
            checkbox = ui.CheckBox(
                width=35,
                height=35,
                style={
                    "checked_color": 0xFFFFFFFF,  # Pure white checkmark - very bright
                    "unchecked_color": 0xFF666666,  # Darker gray when unchecked
                    "border_color": 0xFFE0E0E0,  # Bright light gray border
                    "background_color": 0xFF1A1A1A,  # Very dark background for contrast
                    "font_size": 18,  # Larger checkmark
                    "color": 0xFFFFFFFF,  # White color for checkmark
                }
            )
            checkbox.model.add_value_changed_fn(
                lambda m, doc=document: self._toggle_document_selection(doc, m.get_value_as_bool())
            )
            self._document_checkboxes[document] = checkbox
            
            # Document type indicator
            doc_type = "FILE"
            if document.endswith((".pdf", ".PDF")):
                doc_type = "PDF"
            elif document.endswith((".docx", ".doc")):
                doc_type = "DOC"
            elif document.endswith((".txt", ".md")):
                doc_type = "TXT"
            
            ui.Label(doc_type, width=40, style={"font_size": 10})
            
            # Document name
            with ui.VStack(spacing=2):
                ui.Spacer()
                ui.Label(
                    document,
                    style={"font_size": 13, "color": 0xFFE0E0E0},
                    word_wrap=False
                )
                ui.Spacer()
            
            ui.Spacer()
    
    def _toggle_document_selection(self, document: str, selected: bool):
        """Toggle document selection."""
        if selected:
            self._selected_documents.add(document)
        else:
            self._selected_documents.discard(document)
        
        self._status_label.text = f"Selected: {len(self._selected_documents)} documents"
    
    def _filter_documents(self, model):
        """Filter documents based on search query."""
        # TODO: Implement filtering
        pass
    
    def _show_create_collection_dialog(self):
        """Show dialog to create new collection."""
        dialog = ui.Window(
            "Create New Collection", width=360, height=180, dockPreference=ui.DockPreference.DISABLED
        )
        
        def _submit():
            name = name_field.model.get_value_as_string().strip()
            if not name:
                self._status_label.text = " Collection name cannot be empty"
                return
            self._create_collection(name, dialog)
        
        with dialog.frame:
            with ui.VStack(spacing=12, style={"margin": 18}):
                ui.Label("Collection Name:", style={"font_size": 14})
                name_field = ui.StringField(height=30)
                name_field.model.add_end_edit_fn(lambda m: _submit())
                
                ui.Spacer()
                
                with ui.HStack(spacing=12):
                    ui.Spacer()
                    ui.Button(
                        "Cancel",
                        width=100,
                        clicked_fn=lambda: self._close_dialog(dialog)
                    )
                    ui.Button(
                        "Create",
                        width=120,
                        clicked_fn=_submit,
                        style={"background_color": 0xFF3B82F6}
                    )
    
    def _create_collection(self, name: str, dialog: ui.Window):
        """Create a new collection."""
        if not name.strip():
            self._status_label.text = " Collection name cannot be empty"
            return
        
        try:
            result = self._ingestor_tool.invoke({
                "action": "create_collection",
                "collection_name": name.strip()
            })
            self._status_label.text = f" Created collection: {name}"
            dialog.visible = False
            self._refresh_collections()
        except Exception as e:
            logger.error(f"Failed to create collection: {e}")
            self._status_label.text = f" Error: {str(e)}"

    @staticmethod
    def _close_dialog(dialog: ui.Window):
        """Utility to close dialog windows safely."""
        if dialog:
            dialog.visible = False
    
    def _delete_collection(self):
        """Delete the selected collection."""
        if not self._selected_collections:
            self._status_label.text = " Please select a collection first"
            return
        
        # Use first selected collection for deletion
        collection_name = self._selected_collections[0]
        
        # Show confirmation dialog
        dialog = ui.Window(
            "Delete Collection",
            width=450,
            height=220,
            dockPreference=ui.DockPreference.DISABLED
        )
        dialog.visible = True
        
        def _confirm_delete():
            dialog.visible = False
            
            try:
                result = self._ingestor_tool.invoke({
                    "action": "delete_collection",
                    "collection_name": collection_name
                })
                
                if "Successfully deleted" in result:
                    self._status_label.text = f" Successfully deleted collection: {collection_name}"
                    # Remove from selected collections
                    if collection_name in self._selected_collections:
                        self._selected_collections.remove(collection_name)
                    # Update checkbox
                    if collection_name in self._collection_checkboxes:
                        self._collection_checkboxes[collection_name].model.set_value(False)
                    # Update label
                    if self._selected_collections_label:
                        if self._selected_collections:
                            display_text = ", ".join(self._selected_collections)
                            if len(display_text) > 60:
                                display_text = display_text[:57] + "..."
                        else:
                            display_text = "None"
                        self._selected_collections_label.text = display_text
                    # Clear documents if no collection selected
                    if not self._selected_collections:
                        self._collection_title_label.text = "Select collections"
                        self._documents = []
                        self._render_documents()
                        self._document_count_label.text = "0 documents"
                    self._refresh_collections()
                else:
                    self._status_label.text = f" Error: {result}"
            except Exception as e:
                logger.error(f"Failed to delete collection: {e}")
                self._status_label.text = f" Error: {str(e)}"
        
        with dialog.frame:
            with ui.VStack(spacing=12, style={"margin": 18}):
                ui.Label(
                    f"Are you sure you want to delete collection '{collection_name}'?",
                    style={"font_size": 14, "color": 0xFFE0E0E0},
                    word_wrap=True
                )
                ui.Label(
                    "This action cannot be undone. All documents in this collection will be permanently deleted.",
                    style={"font_size": 12, "color": 0xFFEF4444},
                    word_wrap=True
                )
                
                ui.Spacer(height=10)
                
                with ui.HStack(spacing=12, height=40):
                    ui.Spacer()
                    ui.Button(
                        "Cancel",
                        width=100,
                        height=35,
                        clicked_fn=lambda: setattr(dialog, "visible", False)
                    )
                    ui.Button(
                        "Delete",
                        width=100,
                        height=35,
                        clicked_fn=_confirm_delete,
                        style={"background_color": 0xFFEF4444}
                    )
    
    def _upload_documents(self):
        """Open file picker to upload documents."""
        if not self._selected_collections:
            self._status_label.text = " Please select a collection first"
            return
        
        file_dialog = filepicker.FilePickerDialog(
            "Upload Documents",
            apply_button_label="Upload",
            click_apply_handler=lambda filename, dirname: self._handle_file_upload(filename, dirname),
            allow_multi_selection=True
        )
        file_dialog.show()
    
    def _upload_folder(self):
        """Open folder picker to upload all documents in folder."""
        if not self._selected_collections:
            self._status_label.text = " Please select a collection first"
            return
        
        # TODO: Implement folder upload
        self._status_label.text = " Folder upload: Not implemented yet"
    
    def _handle_file_upload(self, filename: str, dirname: str):
        """Handle file upload with progress tracking."""
        if not filename or not self._selected_collections:
            return
        
        filepath = os.path.join(dirname, filename)
        
        # Show progress bar
        self._upload_in_progress = True
        if self._progress_container:
            self._progress_container.visible = True
        if hasattr(self, '_progress_model') and self._progress_model:
            self._progress_model.set_value(0.0)
        if self._upload_progress_label:
            self._upload_progress_label.text = "0%"
        
        self._status_label.text = f" Uploading {filename}..."
        
        try:
            import threading
            
            def update_progress_ui(progress):
                """Update progress bar from UI thread."""
                try:
                    import omni.kit.app
                    app = omni.kit.app.get_app()
                    if app:
                        # Schedule update on main thread
                        def update():
                            if hasattr(self, '_progress_model') and self._progress_model:
                                self._progress_model.set_value(progress)
                            if self._upload_progress_label:
                                self._upload_progress_label.text = f"{int(progress * 100)}%"
                        app.post_update_event(update)
                except Exception as e:
                    logger.debug(f"Could not update progress UI: {e}")
            
            def upload_with_progress():
                """Upload in background thread with progress updates."""
                try:
                    # Start upload
                    result = self._ingestor_tool.invoke({
                        "action": "upload",
                        "filepaths": [filepath],
                        "collection_name": self._selected_collections[0] if self._selected_collections else "",
                        "blocking": True
                    })
                    
                    # Update to 100%
                    update_progress_ui(1.0)
                    
                    # Hide progress bar after a short delay and show notification
                    import time
                    time.sleep(0.5)
                    
                    # Schedule UI updates on main thread
                    def finish_upload():
                        # Show success notification
                        self._show_upload_success_notification(filename, result)
                        
                        # Refresh documents
                        self._refresh_documents()
                        
                        # Reset progress
                        self._upload_in_progress = False
                        if self._progress_container:
                            self._progress_container.visible = False
                        
                        self._status_label.text = f"  Upload completed: {filename}"
                    
                    try:
                        import omni.kit.app
                        app = omni.kit.app.get_app()
                        if app:
                            app.post_update_event(finish_upload)
                        else:
                            finish_upload()
                    except:
                        finish_upload()
                    
                except Exception as e:
                    logger.error(f"Failed to upload document: {e}")
                    
                    def show_error():
                        self._upload_in_progress = False
                        if self._progress_container:
                            self._progress_container.visible = False
                        self._status_label.text = f" Error: {str(e)}"
                        self._show_error_notification(f"Upload failed: {str(e)}")
                    
                    try:
                        import omni.kit.app
                        app = omni.kit.app.get_app()
                        if app:
                            app.post_update_event(show_error)
                        else:
                            show_error()
                    except:
                        show_error()
            
            # Run upload in background thread
            thread = threading.Thread(target=upload_with_progress, daemon=True)
            thread.start()
            
            # Simulate progress updates (in real implementation, this would come from nvidia_rag)
            def simulate_progress():
                import time
                for i in range(1, 10):
                    if not self._upload_in_progress:
                        break
                    time.sleep(0.2)
                    update_progress_ui(i / 10.0)
            
            progress_thread = threading.Thread(target=simulate_progress, daemon=True)
            progress_thread.start()
            
        except Exception as e:
            logger.error(f"Failed to start upload: {e}")
            self._upload_in_progress = False
            if self._progress_container:
                self._progress_container.visible = False
            self._status_label.text = f" Error: {str(e)}"
            self._show_error_notification(f"Upload failed: {str(e)}")
    
    def _show_upload_success_notification(self, filename: str, result: str):
        """Show success notification popup."""
        dialog = ui.Window(
            "Upload Successful",
            width=400,
            height=200,
            dockPreference=ui.DockPreference.DISABLED
        )
        
        with dialog.frame:
            with ui.VStack(spacing=12, style={"margin": 18}):
                ui.Label(
                    f" Successfully uploaded: {filename}",
                    style={"font_size": 16, "color": 0xFF76B900}
                )
                
                # Show result summary
                result_lines = result.split("\n")[:3]  # Show first 3 lines
                for line in result_lines:
                    if line.strip():
                        ui.Label(
                            line.strip(),
                            style={"font_size": 12, "color": 0xFFE0E0E0},
                            word_wrap=True
                        )
                
                ui.Spacer()
                
                ui.Button(
                    "OK",
                    width=100,
                    clicked_fn=lambda: setattr(dialog, "visible", False),
                    style={"background_color": 0xFF3B82F6}
                )
    
    def _show_error_notification(self, error_message: str):
        """Show error notification popup."""
        dialog = ui.Window(
            "Upload Error",
            width=400,
            height=180,
            dockPreference=ui.DockPreference.DISABLED
        )
        
        with dialog.frame:
            with ui.VStack(spacing=12, style={"margin": 18}):
                ui.Label(
                    " Upload Failed",
                    style={"font_size": 16, "color": 0xFFEF4444}
                )
                
                ui.Label(
                    error_message,
                    style={"font_size": 12, "color": 0xFFE0E0E0},
                    word_wrap=True
                )
                
                ui.Spacer()
                
                ui.Button(
                    "OK",
                    width=100,
                    clicked_fn=lambda: setattr(dialog, "visible", False),
                    style={"background_color": 0xFFEF4444}
                )
    
    def _delete_selected_documents(self):
        """Delete selected documents."""
        if not self._selected_documents:
            self._status_label.text = " No documents selected"
            return
        
        if not self._selected_collections:
            self._status_label.text = " Please select a collection first"
            return
        
        # Show confirmation dialog
        dialog = ui.Window(
            "Delete Documents",
            width=480,
            height=300,
            dockPreference=ui.DockPreference.DISABLED
        )
        dialog.visible = True
        
        def _confirm_delete():
            # Get actual document names and source paths
            document_names_to_delete = [self._document_map.get(display_name, display_name) for display_name in self._selected_documents]
            docs_with_source = []
            source_paths_to_delete = []
            for actual_name in document_names_to_delete:
                source_path = self._document_source_map.get(actual_name)
                if source_path:
                    docs_with_source.append(actual_name)
                    source_paths_to_delete.append(source_path)
                    logger.info(
                        f"[RAG Manager] Prepared source path for deletion: doc='{actual_name}', source='{source_path}'"
                    )
            
            collection_name = self._selected_collections[0] if self._selected_collections else ""
            dialog.visible = False
            
            pending_docs = document_names_to_delete.copy()
            success = False
            deleted_count = 0
            result_str = None
            
            try:
                # Strategy 0: Delete using exact source paths from vectorstore (if available)
                if source_paths_to_delete:
                    vdb_op = getattr(self._ingestor_tool._ingestor, "vdb_op", None)
                    if not vdb_op:
                        try:
                            from nvidia_rag.utils.vdb import _get_vdb_op
                            from nvidia_rag.utils.common import get_config
                            
                            config = get_config()
                            vdb_op = _get_vdb_op(
                                vdb_endpoint=config.vector_store.url,
                                collection_name=collection_name
                            )
                            if vdb_op:
                                logger.info("[RAG Manager] Created temporary vdb_op for direct source path deletion.")
                        except Exception as vdb_error:
                            logger.warning(f"[RAG Manager] Could not create vdb_op for deletion: {vdb_error}")
                    
                    if vdb_op:
                        try:
                            logger.info(
                                f"[RAG Manager] Attempting direct deletion via source paths: {source_paths_to_delete}"
                            )
                            if vdb_op.delete_documents(collection_name, source_paths_to_delete):
                                deleted_count += len(source_paths_to_delete)
                                # Remove documents that had source paths from pending list
                                pending_docs = [
                                    name for name in pending_docs if name not in docs_with_source
                                ]
                                logger.info(
                                    f"[RAG Manager] Direct deletion via source paths succeeded for "
                                    f"{len(source_paths_to_delete)} document(s)."
                                )
                                if not pending_docs:
                                    success = True
                                    result_str = (
                                        f"Successfully deleted {deleted_count} document(s) using source paths."
                                    )
                            else:
                                logger.warning("[RAG Manager] Direct deletion via source paths returned False.")
                                result_str = "Direct deletion via source paths failed."
                        except Exception as direct_error:
                            logger.warning(f"[RAG Manager] Direct deletion via source paths failed: {direct_error}")
                
                # Strategies 1 & 2: Use ingestor delete API with/without upload path for remaining docs
                if pending_docs:
                    deletion_strategies = [
                        ("without_path", False),  # Try filename only first (most common)
                        ("with_path", True),     # Then try with full upload path
                    ]
                    
                    for strategy_name, include_upload_path in deletion_strategies:
                        if not pending_docs:
                            break
                        
                        logger.info(
                            f"[RAG Manager] Attempting deletion strategy '{strategy_name}' with document names: {pending_docs}"
                        )
                        try:
                            result = self._ingestor_tool.invoke({
                                "action": "delete",
                                "collection_name": collection_name,
                                "document_names": pending_docs,
                                "include_upload_path": include_upload_path
                            })
                            
                            result_str = result if isinstance(result, str) else str(result)
                            result_lower = result_str.lower()
                            
                            if "successfully deleted" in result_lower:
                                import re
                                
                                match = re.search(r"(\d+)", result_str)
                                deleted_this_round = int(match.group(1)) if match else len(pending_docs)
                                deleted_count += deleted_this_round
                                pending_docs = []
                                success = True
                                logger.info(
                                    f"[RAG Manager] Deletion succeeded with strategy '{strategy_name}' "
                                    f"for approximately {deleted_this_round} document(s)."
                                )
                                break
                            else:
                                logger.warning(
                                    f"[RAG Manager] Deletion failed with strategy '{strategy_name}': {result_str}"
                                )
                        except Exception as e:
                            result_str = f"Error: {str(e)}"
                            logger.warning(
                                f"[RAG Manager] Deletion error with strategy '{strategy_name}': {result_str}"
                            )
                
                # Update UI based on aggregated result
                if not pending_docs and deleted_count > 0:
                    self._status_label.text = f" Successfully deleted {deleted_count} document(s)"
                    # Clear selection and refresh
                    self._selected_documents.clear()
                    for checkbox in self._document_checkboxes.values():
                        checkbox.model.set_value(False)
                    self._refresh_documents()
                elif deleted_count > 0:
                    self._status_label.text = (
                        f" Deleted {deleted_count} document(s), but {len(pending_docs)} could not be deleted. "
                        f"Last result: {result_str}"
                    )
                    logger.error(
                        f"[RAG Manager] Partial deletion: removed {deleted_count}, "
                        f"failed to delete {pending_docs}. Last result: {result_str}"
                    )
                    self._refresh_documents()
                else:
                    self._status_label.text = f" Error: Could not delete documents. Last error: {result_str}"
                    logger.error(f"[RAG Manager] All deletion strategies failed. Last result: {result_str}")
                
                logger.info(f"[RAG Manager] Delete result summary: {result_str}")
            except Exception as e:
                logger.error(f"Failed to delete documents: {e}", exc_info=True)
                self._status_label.text = f" Error: {str(e)}"
        
        with dialog.frame:
            with ui.VStack(spacing=12, style={"margin": 18}):
                ui.Label(
                    f"Are you sure you want to delete {len(self._selected_documents)} document(s)?",
                    style={"font_size": 14, "color": 0xFFE0E0E0},
                    word_wrap=True
                )
                ui.Label(
                    "This action cannot be undone.",
                    style={"font_size": 12, "color": 0xFFEF4444},
                    word_wrap=True
                )
                
                # Show list of documents to be deleted (limit to first 5)
                doc_list = list(self._selected_documents)[:5]
                if doc_list:
                    with ui.VStack(spacing=4):
                        ui.Label("Documents to delete:", style={"font_size": 12, "color": 0xFF888888})
                        for doc in doc_list:
                            ui.Label(
                                f"  • {doc}",
                                style={"font_size": 11, "color": 0xFFAAAAAA},
                                word_wrap=True
                            )
                        if len(self._selected_documents) > 5:
                            ui.Label(
                                f"  ... and {len(self._selected_documents) - 5} more",
                                style={"font_size": 11, "color": 0xFF888888}
                            )
                
                ui.Spacer(height=10)
                
                with ui.HStack(spacing=12, height=40):
                    ui.Spacer()
                    ui.Button(
                        "Cancel",
                        width=100,
                        height=35,
                        clicked_fn=lambda: setattr(dialog, "visible", False)
                    )
                    ui.Button(
                        "Delete",
                        width=100,
                        height=35,
                        clicked_fn=_confirm_delete,
                        style={"background_color": 0xFFEF4444}
                    )