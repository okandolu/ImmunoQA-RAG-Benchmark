"""Persistent vector store management for RAG evaluation."""
import os
from pathlib import Path
from typing import List, Optional

from llama_index.core import VectorStoreIndex, StorageContext, load_index_from_storage

import config


class VectorStoreManager:
    """Manages building, saving, and loading persistent vector stores."""

    def __init__(self, base_dir: str = "./vector_stores"):
        """
        Initialize the vector store manager.

        Args:
            base_dir: Base directory where vector stores will be saved
        """
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(exist_ok=True)

    def get_store_path(self, strategy_name: str) -> Path:
        """Get the storage path for a given chunking strategy."""
        return self.base_dir / strategy_name

    def store_exists(self, strategy_name: str) -> bool:
        """Check if a vector store already exists for a given strategy."""
        store_path = self.get_store_path(strategy_name)
        return store_path.exists() and (store_path / "docstore.json").exists()

    def build_and_save_index(
        self,
        nodes: List,
        strategy_name: str,
        embed_model,
        force_rebuild: bool = False
    ) -> VectorStoreIndex:
        """
        Build a vector index from nodes and save it to disk.

        Args:
            nodes: List of document nodes/chunks
            strategy_name: Name of the chunking strategy (e.g., 'naive', 'semantic')
            embed_model: Embedding model to use
            force_rebuild: If True, rebuild even if index exists

        Returns:
            VectorStoreIndex: The built (or loaded) vector index
        """
        store_path = self.get_store_path(strategy_name)

        # Check if index already exists and we're not forcing rebuild
        if self.store_exists(strategy_name) and not force_rebuild:
            print(f"Vector store for '{strategy_name}' already exists. Loading from disk...")
            return self.load_index(strategy_name, embed_model)

        # Build new index
        print(f"Building vector index for '{strategy_name}' strategy...")
        print(f"Processing {len(nodes)} chunks...")

        index = VectorStoreIndex(nodes, embed_model=embed_model)

        # Save to disk
        print(f"Saving vector store to {store_path}...")
        index.storage_context.persist(persist_dir=str(store_path))
        print(f"Vector store saved successfully!")

        return index

    def load_index(
        self,
        strategy_name: str,
        embed_model
    ) -> VectorStoreIndex:
        """
        Load a previously saved vector index from disk.

        Args:
            strategy_name: Name of the chunking strategy
            embed_model: Embedding model to use

        Returns:
            VectorStoreIndex: The loaded vector index

        Raises:
            FileNotFoundError: If the vector store doesn't exist
        """
        store_path = self.get_store_path(strategy_name)

        if not self.store_exists(strategy_name):
            raise FileNotFoundError(
                f"Vector store for '{strategy_name}' not found at {store_path}. "
                f"Please build it first using build_indexes.py"
            )

        print(f"Loading vector store for '{strategy_name}' from {store_path}...")
        storage_context = StorageContext.from_defaults(persist_dir=str(store_path))
        index = load_index_from_storage(storage_context, embed_model=embed_model)
        print(f"Vector store loaded successfully!")

        return index

    def delete_index(self, strategy_name: str) -> bool:
        """
        Delete a saved vector index.

        Args:
            strategy_name: Name of the chunking strategy

        Returns:
            bool: True if deleted, False if didn't exist
        """
        store_path = self.get_store_path(strategy_name)

        if not self.store_exists(strategy_name):
            print(f"Vector store for '{strategy_name}' doesn't exist.")
            return False

        import shutil
        shutil.rmtree(store_path)
        print(f"Deleted vector store for '{strategy_name}'")
        return True

    def list_available_stores(self) -> List[str]:
        """List all available vector stores."""
        if not self.base_dir.exists():
            return []

        stores = []
        for item in self.base_dir.iterdir():
            if item.is_dir() and (item / "docstore.json").exists():
                stores.append(item.name)

        return stores

    def get_store_info(self, strategy_name: str) -> dict:
        """Get information about a stored index."""
        store_path = self.get_store_path(strategy_name)

        if not self.store_exists(strategy_name):
            return {"exists": False}

        import json
        docstore_file = store_path / "docstore.json"

        info = {
            "exists": True,
            "path": str(store_path),
            "size_mb": sum(f.stat().st_size for f in store_path.rglob('*') if f.is_file()) / (1024 * 1024)
        }

        try:
            with open(docstore_file, 'r') as f:
                docstore = json.load(f)
                info["num_documents"] = len(docstore.get("docstore/data", {}))
        except Exception as e:
            info["error"] = str(e)

        return info
