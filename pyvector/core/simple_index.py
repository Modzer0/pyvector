"""
Simple vector index implementation using pure NumPy.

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

from typing import List, Tuple
import numpy as np


class SimpleVectorIndex:
    """Simple vector index using brute-force search with NumPy."""
    
    def __init__(self, dimension: int):
        """Initialize the index.
        
        Args:
            dimension: Vector dimension.
        """
        self.dimension = dimension
        self.vectors = []
        self.ntotal = 0
    
    def add(self, vectors: np.ndarray) -> None:
        """Add vectors to the index.
        
        Args:
            vectors: Array of vectors to add, shape (n_vectors, dimension).
        """
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        
        if vectors.shape[1] != self.dimension:
            raise ValueError(f"Vector dimension {vectors.shape[1]} doesn't match index dimension {self.dimension}")
        
        self.vectors.append(vectors)
        self.ntotal += vectors.shape[0]
    
    def search(self, query_vectors: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """Search for similar vectors.
        
        Args:
            query_vectors: Query vectors, shape (n_queries, dimension).
            k: Number of results to return.
            
        Returns:
            Tuple of (scores, indices) arrays.
        """
        if not self.vectors:
            return np.array([[]]), np.array([[]])
        
        if query_vectors.ndim == 1:
            query_vectors = query_vectors.reshape(1, -1)
        
        # Concatenate all stored vectors
        all_vectors = np.vstack(self.vectors)
        
        # Compute cosine similarity (inner product for normalized vectors)
        similarities = np.dot(query_vectors, all_vectors.T)
        
        # Get top k results
        k = min(k, all_vectors.shape[0])
        top_k_indices = np.argsort(similarities, axis=1)[:, -k:][:, ::-1]  # Sort descending
        
        # Get corresponding scores
        scores = np.array([similarities[i, top_k_indices[i]] for i in range(len(query_vectors))])
        
        return scores, top_k_indices