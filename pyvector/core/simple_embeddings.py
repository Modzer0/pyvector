"""
Simple embedding provider using basic text processing.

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

import hashlib
from typing import List, Union
import numpy as np


class SimpleEmbeddingProvider:
    """Simple embedding provider using hash-based embeddings."""
    
    def __init__(self, dimension: int = 384):
        """Initialize the simple embedding provider.
        
        Args:
            dimension: Embedding dimension.
        """
        self.dimension = dimension
        self.model_name = f"simple-hash-{dimension}d"
    
    def encode(self, texts: Union[str, List[str]]) -> Union[np.ndarray, List[np.ndarray]]:
        """Encode text(s) into embeddings using hash-based approach.
        
        Args:
            texts: Single text string or list of text strings.
            
        Returns:
            Numpy array of embeddings or list of arrays.
        """
        if isinstance(texts, str):
            return self._hash_to_vector(texts)
        else:
            return [self._hash_to_vector(text) for text in texts]
    
    def encode_batch(self, texts: List[str], batch_size: int = 32) -> List[np.ndarray]:
        """Encode a batch of texts.
        
        Args:
            texts: List of text strings to encode.
            batch_size: Ignored for simple implementation.
            
        Returns:
            List of embedding arrays.
        """
        return [self._hash_to_vector(text) for text in texts]
    
    def _hash_to_vector(self, text: str) -> np.ndarray:
        """Convert text to vector using hash-based approach.
        
        Args:
            text: Input text.
            
        Returns:
            Embedding vector.
        """
        # Create multiple hashes to fill the dimension
        vectors = []
        
        # Use different hash functions and seeds
        for i in range(0, self.dimension, 32):  # SHA256 gives 32 bytes
            seed_text = f"{text}_{i}"
            hash_bytes = hashlib.sha256(seed_text.encode()).digest()
            
            # Convert bytes to floats in [-1, 1] range
            hash_floats = np.frombuffer(hash_bytes, dtype=np.uint8).astype(np.float32)
            hash_floats = (hash_floats / 127.5) - 1.0  # Normalize to [-1, 1]
            
            vectors.extend(hash_floats)
        
        # Trim to exact dimension and normalize
        vector = np.array(vectors[:self.dimension], dtype=np.float32)
        vector = vector / np.linalg.norm(vector)  # L2 normalize
        
        return vector