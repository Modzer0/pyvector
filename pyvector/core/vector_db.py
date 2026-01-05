"""
Core vector database implementation with FAISS or fallback to simple index.

Copyright (C) 2025 PyVector

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import json
import os
import pickle
from typing import Dict, List, Optional, Tuple, Any, Union
import numpy as np

from pyvector.core.embeddings import EmbeddingProvider
from pyvector.exceptions import VectorNotFoundError, InvalidDimensionError, PyVectorError

# Try to import FAISS, fall back to simple implementation if not available
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    faiss = None

# Always import SimpleVectorIndex for fallback
from pyvector.core.simple_index import SimpleVectorIndex


class VectorDatabase:
    """Lightweight vector database using FAISS for similarity search."""
    
    def __init__(self, 
                 dimension: Optional[int] = None,
                 embedding_provider: Optional[EmbeddingProvider] = None,
                 index_type: str = "flat"):
        """Initialize the vector database.
        
        Args:
            dimension: Vector dimension. If None, will be inferred from embedding provider.
            embedding_provider: Provider for text embeddings. If None, creates default.
            index_type: Type of FAISS index ("flat", "ivf", "hnsw").
        """
        self.embedding_provider = embedding_provider or EmbeddingProvider()
        self.dimension = dimension or self.embedding_provider.dimension
        self.index_type = index_type
        
        # Initialize FAISS index
        self._index = self._create_index()
        
        # Storage for metadata
        self._metadata: Dict[int, Dict[str, Any]] = {}
        self._id_counter = 0
        
    def _create_index(self) -> Union["faiss.Index", SimpleVectorIndex]:
        """Create appropriate index based on availability and type."""
        if FAISS_AVAILABLE:
            if self.index_type == "flat":
                return faiss.IndexFlatIP(self.dimension)  # Inner product for cosine similarity
            elif self.index_type == "ivf":
                quantizer = faiss.IndexFlatIP(self.dimension)
                return faiss.IndexIVFFlat(quantizer, self.dimension, 100)  # 100 clusters
            elif self.index_type == "hnsw":
                return faiss.IndexHNSWFlat(self.dimension, 32)  # 32 connections per node
            else:
                raise ValueError(f"Unsupported index type: {self.index_type}")
        else:
            # Fallback to simple implementation
            return SimpleVectorIndex(self.dimension)
    
    def add_text(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> int:
        """Add text to the database by generating embeddings.
        
        Args:
            text: Text to add to the database.
            metadata: Optional metadata to associate with the text.
            
        Returns:
            ID of the added vector.
        """
        embedding = self.embedding_provider.encode(text)
        return self.add_vector(embedding, metadata={"text": text, **(metadata or {})})
    
    def add_vector(self, vector: np.ndarray, metadata: Optional[Dict[str, Any]] = None) -> int:
        """Add a vector to the database.
        
        Args:
            vector: Vector to add.
            metadata: Optional metadata to associate with the vector.
            
        Returns:
            ID of the added vector.
            
        Raises:
            InvalidDimensionError: If vector dimension doesn't match.
        """
        if len(vector) != self.dimension:
            raise InvalidDimensionError(
                f"Vector dimension {len(vector)} doesn't match database dimension {self.dimension}"
            )
        
        # Normalize vector for cosine similarity
        normalized_vector = vector / np.linalg.norm(vector)
        
        # Add to FAISS index
        self._index.add(normalized_vector.reshape(1, -1).astype(np.float32))
        
        # Store metadata
        vector_id = self._id_counter
        self._metadata[vector_id] = metadata or {}
        self._id_counter += 1
        
        return vector_id
    
    def search_text(self, query: str, k: int = 5) -> List[Tuple[int, float, Dict[str, Any]]]:
        """Search for similar texts using text query.
        
        Args:
            query: Text query to search for.
            k: Number of results to return.
            
        Returns:
            List of tuples (id, similarity_score, metadata).
        """
        query_embedding = self.embedding_provider.encode(query)
        return self.search_vector(query_embedding, k)
    
    def search_vector(self, query_vector: np.ndarray, k: int = 5) -> List[Tuple[int, float, Dict[str, Any]]]:
        """Search for similar vectors.
        
        Args:
            query_vector: Query vector.
            k: Number of results to return.
            
        Returns:
            List of tuples (id, similarity_score, metadata).
            
        Raises:
            InvalidDimensionError: If query vector dimension doesn't match.
        """
        if len(query_vector) != self.dimension:
            raise InvalidDimensionError(
                f"Query vector dimension {len(query_vector)} doesn't match database dimension {self.dimension}"
            )
        
        if self._index.ntotal == 0:
            return []
        
        # Normalize query vector
        normalized_query = query_vector / np.linalg.norm(query_vector)
        
        # Search
        scores, indices = self._index.search(
            normalized_query.reshape(1, -1).astype(np.float32), 
            min(k, self._index.ntotal)
        )
        
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx != -1:  # Valid result
                results.append((int(idx), float(score), self._metadata.get(int(idx), {})))
        
        return results
    
    def get_vector(self, vector_id: int) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Get vector and metadata by ID.
        
        Args:
            vector_id: ID of the vector to retrieve.
            
        Returns:
            Tuple of (vector, metadata).
            
        Raises:
            VectorNotFoundError: If vector ID doesn't exist.
        """
        if vector_id not in self._metadata:
            raise VectorNotFoundError(f"Vector with ID {vector_id} not found")
        
        # FAISS doesn't provide direct vector retrieval, so we store this separately
        # For now, return empty vector - in production, you'd want to store vectors separately
        return np.zeros(self.dimension), self._metadata[vector_id]
    
    def delete_vector(self, vector_id: int) -> None:
        """Delete a vector from the database.
        
        Args:
            vector_id: ID of the vector to delete.
            
        Raises:
            VectorNotFoundError: If vector ID doesn't exist.
        """
        if vector_id not in self._metadata:
            raise VectorNotFoundError(f"Vector with ID {vector_id} not found")
        
        # Remove metadata
        del self._metadata[vector_id]
        
        # Note: FAISS doesn't support efficient deletion, so we just remove metadata
        # In production, you'd want to rebuild the index periodically
    
    def count(self) -> int:
        """Get the number of vectors in the database."""
        return self._index.ntotal
    
    def save(self, filepath: str) -> None:
        """Save the database to disk.
        
        Args:
            filepath: Path to save the database.
        """
        try:
            # Save index
            if FAISS_AVAILABLE and hasattr(self._index, 'write_index'):
                faiss.write_index(self._index, f"{filepath}.index")
            else:
                # Save simple index
                with open(f"{filepath}.index", "wb") as f:
                    pickle.dump(self._index, f)
            
            # Save metadata and configuration
            config = {
                "dimension": self.dimension,
                "index_type": self.index_type,
                "id_counter": self._id_counter,
                "metadata": self._metadata,
                "embedding_model": self.embedding_provider.model_name,
                "faiss_available": FAISS_AVAILABLE
            }
            
            with open(f"{filepath}.config", "w") as f:
                json.dump(config, f, indent=2)
                
        except Exception as e:
            raise PyVectorError(f"Failed to save database: {e}")
    
    @classmethod
    def load(cls, filepath: str) -> "VectorDatabase":
        """Load a database from disk.
        
        Args:
            filepath: Path to load the database from.
            
        Returns:
            Loaded VectorDatabase instance.
        """
        try:
            # Load configuration
            with open(f"{filepath}.config", "r") as f:
                config = json.load(f)
            
            # Create embedding provider
            embedding_provider = EmbeddingProvider(config["embedding_model"])
            
            # Create database instance
            db = cls(
                dimension=config["dimension"],
                embedding_provider=embedding_provider,
                index_type=config["index_type"]
            )
            
            # Load index
            if config.get("faiss_available", True) and FAISS_AVAILABLE:
                db._index = faiss.read_index(f"{filepath}.index")
            else:
                # Load simple index
                with open(f"{filepath}.index", "rb") as f:
                    db._index = pickle.load(f)
            
            # Restore metadata and counter
            db._metadata = {int(k): v for k, v in config["metadata"].items()}
            db._id_counter = config["id_counter"]
            
            return db
            
        except Exception as e:
            raise PyVectorError(f"Failed to load database: {e}")