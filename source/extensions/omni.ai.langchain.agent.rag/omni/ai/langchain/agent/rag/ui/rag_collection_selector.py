"""
RAG Collection Selector Widget

A compact UI widget for selecting collections in RAG Chat.
Can be displayed as a floating window or integrated into Chat USD UI.
"""

import logging
import omni.ui as ui
from typing import Optional, List, Callable, Dict, Any
import asyncio

logger = logging.getLogger(__name__)


class RAGCollectionSelectorWidget:
    """
    A widget that can be embedded in other UIs (like Chat USD).
    
    Usage:
        widget = RAGCollectionSelectorWidget()
        widget.set_collection_changed_callback(lambda name: print(f"Selected: {name}"))
        # Add widget.frame to your UI
    """
    
    def __init__(self):
        self._selected_collections: List[str] = []  # Changed to list for multi-select
        self._collections: List[str] = []
        self._collection_changed_callback: Optional[Callable[[List[str]], None]] = None  # Changed to accept list
        self._ingestor_tool = None
        self.frame = None
        self._collection_checkboxes: Dict[str, ui.CheckBox] = {}  # CheckBox for each collection
        self._current_label = None
        self._collections_scroll = None  # ScrollFrame for collections list
        self._collections_list = None  # VStack inside ScrollingFrame for collections
        
        self._build_widget()
        self._refresh_collections()
    
    def _build_widget(self):
        """Build the widget UI with CheckBox list for multi-select."""
        with ui.VStack(spacing=5) as self.frame:
            # Header
            with ui.HStack():
                ui.Label("Collections", style={"font_size": 12})
                ui.Spacer()
                refresh_button = ui.Button("🔄", width=30)
                refresh_button.set_clicked_fn(self._refresh_collections)
            
            # Collections list with CheckBoxes (scrollable)
            with ui.ScrollingFrame(
                height=150,
                horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF,
                vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED
            ) as self._collections_scroll:
                with ui.VStack(spacing=3) as self._collections_list:
                    # Collections will be added here dynamically
                    pass
            
            # Selected collections display
            with ui.VStack(spacing=2):
                with ui.HStack():
                    ui.Label("Selected:", style={"font_size": 10, "color": 0xFF888888})
                    ui.Spacer()
                self._current_label = ui.Label("None", style={"font_size": 10, "color": 0xFF00AA00})
    
    def set_collection_changed_callback(self, callback: Callable[[List[str]], None]):
        """Set callback to be called when collection selection changes.
        
        Args:
            callback: Function that receives a list of selected collection names
        """
        self._collection_changed_callback = callback
    
    def _on_collection_toggled(self, collection_name: str, checked: bool):
        """Handle collection CheckBox toggle."""
        try:
            if checked:
                # Add to selected collections
                if collection_name not in self._selected_collections:
                    self._selected_collections.append(collection_name)
            else:
                # Remove from selected collections
                if collection_name in self._selected_collections:
                    self._selected_collections.remove(collection_name)
            
            # Update "Selected:" label
            if self._current_label:
                if self._selected_collections:
                    display_text = ", ".join(self._selected_collections)
                    if len(display_text) > 50:  # Truncate if too long
                        display_text = display_text[:47] + "..."
                else:
                    display_text = "None"
                self._current_label.text = display_text
                logger.info(f"[RAG Collection Widget]  Updated Selected label to: {display_text}")
            
            logger.info(f"[RAG Collection Widget]  Selected collections: {self._selected_collections}")
            
            # Call callback if set
            if self._collection_changed_callback:
                try:
                    self._collection_changed_callback(self._selected_collections.copy())  # Pass a copy
                    logger.info(f"[RAG Collection Widget]  Callback called with: {self._selected_collections}")
                except Exception as e:
                    logger.error(f"Error in collection changed callback: {e}")
        except Exception as e:
            logger.error(f"Error in _on_collection_toggled: {e}")
            import traceback
            traceback.print_exc()
    
    def _refresh_collections(self):
        """Refresh the list of collections from vector database."""
        try:
            # Import here to avoid circular dependencies
            from ..rag_ingestor import RAGIngestorTool
            
            if self._ingestor_tool is None:
                self._ingestor_tool = RAGIngestorTool()
            
            # Get collections (same logic as RAGCollectionSelector)
            result = self._ingestor_tool.invoke({
                "action": "list_collections"
            })
            
            # Parse result (format: "Found X collections:\n1. name1 (N documents)\n2. name2 (N documents)")
            collections = []
            if isinstance(result, str):
                import re
                # Try to extract collection names from numbered list format
                pattern = r'\d+\.\s+([^\s(]+)'
                matches = re.findall(pattern, result)
                if matches:
                    collections = [m.strip() for m in matches if m.strip()]
                else:
                    # Fallback: Try to extract after "collections:"
                    if "collections:" in result:
                        parts = result.split("collections:", 1)
                        if len(parts) > 1:
                            collection_str = parts[1].strip()
                            collections = [c.strip() for c in collection_str.split(",") if c.strip()]
                    elif "collection" in result.lower():
                        matches = re.findall(r'["\']([^"\']+)["\']', result)
                        collections = matches if matches else []
            
            # Try direct access if parsing failed
            if not collections:
                try:
                    if hasattr(self._ingestor_tool, '_ingestor') and self._ingestor_tool._ingestor:
                        vdb_op = self._ingestor_tool._ingestor._vdb_op
                        if vdb_op:
                            collections_result = vdb_op.get_collection()
                            if isinstance(collections_result, list):
                                collections = [c.get("collection_name", c) if isinstance(c, dict) else str(c) 
                                             for c in collections_result]
                            elif isinstance(collections_result, dict) and "collections" in collections_result:
                                collections = [c.get("collection_name", c) if isinstance(c, dict) else str(c)
                                              for c in collections_result["collections"]]
                except Exception as e:
                    logger.debug(f"Could not get collections from ingestor: {e}")
            
            # Update UI
            new_collections = collections if collections else []
            
            # Only recreate if collections actually changed
            collections_changed = (new_collections != self._collections)
            
            self._collections = new_collections
            
            # Recreate CheckBox list if collections changed
            if self._collections_list and (collections_changed or not self._collection_checkboxes):
                # Clear old checkboxes
                self._collection_checkboxes.clear()
                
                # Clear existing children
                try:
                    children = list(self._collections_list)
                    for child in children:
                        try:
                            if child:
                                child.destroy()
                        except:
                            pass
                except:
                    pass
                
                # Rebuild CheckBox list
                try:
                    with self._collections_list:
                        if self._collections:
                            for collection_name in sorted(self._collections):
                                with ui.HStack(spacing=5, height=25):
                                    checkbox = ui.CheckBox(width=20)
                                    # Set checked if this collection was previously selected
                                    if collection_name in self._selected_collections:
                                        checkbox.model.set_value(True)
                                    
                                    # Subscribe to changes
                                    checkbox.model.add_value_changed_fn(
                                        lambda m, name=collection_name: self._on_collection_toggled(name, m.get_value_as_bool())
                                    )
                                    
                                    self._collection_checkboxes[collection_name] = checkbox
                                    
                                    # Collection name label
                                    ui.Label(collection_name, style={"font_size": 11})
                        else:
                            ui.Label("No collections available", style={"font_size": 10, "color": 0xFF888888})
                    
                    # Update label with current selections
                    if self._current_label:
                        if self._selected_collections:
                            display_text = ", ".join(self._selected_collections)
                            if len(display_text) > 50:
                                display_text = display_text[:47] + "..."
                        else:
                            display_text = "None"
                        self._current_label.text = display_text
                    
                    logger.info(f"[RAG Collection Widget] Created {len(self._collection_checkboxes)} CheckBoxes for collections")
                except Exception as e:
                    logger.error(f"Error rebuilding CheckBox list: {e}")
                    import traceback
                    traceback.print_exc()
            
            logger.info(f"[RAG Collection Widget] Refreshed {len(self._collections)} collections: {self._collections}")
            
        except Exception as e:
            logger.error(f"Error refreshing collections: {e}")
            self._collections = []
            import traceback
            traceback.print_exc()
    
    def get_selected_collections(self) -> List[str]:
        """Get the currently selected collections."""
        return self._selected_collections.copy()
    
    def set_selected_collections(self, collection_names: List[str]):
        """Set the selected collections programmatically.
        
        Args:
            collection_names: List of collection names to select
        """
        # Update internal state
        self._selected_collections = collection_names.copy() if collection_names else []
        
        # Update CheckBoxes
        for collection_name, checkbox in self._collection_checkboxes.items():
            try:
                is_selected = collection_name in self._selected_collections
                checkbox.model.set_value(is_selected)
            except:
                pass
        
        # Update label
        if self._current_label:
            if self._selected_collections:
                display_text = ", ".join(self._selected_collections)
                if len(display_text) > 50:
                    display_text = display_text[:47] + "..."
            else:
                display_text = "None"
            self._current_label.text = display_text
        
        # Call callback
        if self._collection_changed_callback:
            try:
                self._collection_changed_callback(self._selected_collections.copy())
            except Exception as e:
                logger.error(f"Error in collection changed callback: {e}")
    
    # Backward compatibility methods
    def get_selected_collection(self) -> Optional[str]:
        """Get the first selected collection (backward compatibility)."""
        return self._selected_collections[0] if self._selected_collections else None
    
    def set_selected_collection(self, collection_name: Optional[str]):
        """Set a single selected collection (backward compatibility).
        
        This will replace all current selections with just this one collection.
        """
        if collection_name:
            self.set_selected_collections([collection_name])
        else:
            self.set_selected_collections([])


class RAGCollectionSelectorWindow(ui.Window):
    """Floating window for collection selector (fallback option)."""
    
    WINDOW_WIDTH = 300
    WINDOW_HEIGHT = 150
    
    def __init__(self, window_name="RAG Collection", width=None, height=None):
        super().__init__(
            window_name,
            width=width or self.WINDOW_WIDTH,
            height=height or self.WINDOW_HEIGHT,
            flags=ui.WINDOW_FLAGS_NO_SCROLLBAR
        )
        
        self._widget = None  # Will be created in frame context
        
        with self.frame:
            self._widget = RAGCollectionSelectorWidget()
            self._widget.set_collection_changed_callback(self._on_collection_selected)
    
    def _on_collection_selected(self, collection_names: List[str]):
        """Handle collection selection change.
        
        Args:
            collection_names: List of selected collection names
        """
        try:
            from ..extension import _extension_instance
            if _extension_instance:
                _extension_instance.set_selected_collections(collection_names)
        except Exception as e:
            logger.error(f"Error setting collections: {e}")
    
    def get_selected_collections(self) -> List[str]:
        """Get the currently selected collections."""
        return self._widget.get_selected_collections()
    
    def set_selected_collections(self, collection_names: List[str]):
        """Set the selected collections programmatically."""
        self._widget.set_selected_collections(collection_names)
    
    # Backward compatibility methods
    def get_selected_collection(self) -> Optional[str]:
        """Get the first selected collection (backward compatibility)."""
        return self._widget.get_selected_collection()
    
    def set_selected_collection(self, collection_name: Optional[str]):
        """Set a single selected collection (backward compatibility)."""
        self._widget.set_selected_collection(collection_name)

