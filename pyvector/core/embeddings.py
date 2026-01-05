"""
Embedding generation for text and documents.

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

import os
from typing import List, Optional, Union, Any
import numpy as np

from pyvector.exceptions import EmbeddingError

# Try to import sentence transformers, fall back to simple implementation
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    SentenceTransformer = None  # For type hints
    from pyvector.core.simple_embeddings import SimpleEmbeddingProvider


class EmbeddingProvider:
    """Handles text embedding generation using sentence transformers or fallback."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """Initialize the embedding provider.
        
        Args:
            model_name: Name of the sentence transformer model to use.
                       Default is a lightweight model suitable for local use.
        """
        self.model_name = model_name
        self._model: Optional[Any] = None
        self._dimension: Optional[int] = None
    
    @property
    def model(self) -> Any:
        """Lazy load the embedding model."""
        if self._model is None:
            if SENTENCE_TRANSFORMERS_AVAILABLE:
                try:
                    self._model = SentenceTransformer(self.model_name)
                except Exception as e:
                    raise EmbeddingError(f"Failed to load model {self.model_name}: {e}")
            else:
                # Use simple fallback
                self._model = SimpleEmbeddingProvider(dimension=384)
                print(f"⚠ Using simple hash-based embeddings (sentence-transformers not available)")
        return self._model
    
    @property
    def dimension(self) -> int:
        """Get the embedding dimension."""
        if self._dimension is None:
            if SENTENCE_TRANSFORMERS_AVAILABLE and SentenceTransformer and hasattr(self.model, 'encode'):
                # Get dimension by encoding a test string
                test_embedding = self.encode("test")
                self._dimension = len(test_embedding)
            else:
                # Simple embedding provider
                self._dimension = self.model.dimension
        return self._dimension
    
    def encode(self, texts: Union[str, List[str]]) -> Union[np.ndarray, List[np.ndarray]]:
        """Encode text(s) into embeddings.
        
        Args:
            texts: Single text string or list of text strings.
            
        Returns:
            Numpy array of embeddings or list of arrays.
            
        Raises:
            EmbeddingError: If encoding fails.
        """
        try:
            if SENTENCE_TRANSFORMERS_AVAILABLE and SentenceTransformer and hasattr(self.model, 'encode') and hasattr(self.model, 'convert_to_numpy'):
                embeddings = self.model.encode(texts, convert_to_numpy=True)
                
                if isinstance(texts, str):
                    return embeddings
                else:
                    return [emb for emb in embeddings]
            else:
                # Use simple embedding provider
                return self.model.encode(texts)
                
        except Exception as e:
            raise EmbeddingError(f"Failed to encode texts: {e}")
    
    def encode_batch(self, texts: List[str], batch_size: int = 32) -> List[np.ndarray]:
        """Encode a batch of texts with specified batch size.
        
        Args:
            texts: List of text strings to encode.
            batch_size: Number of texts to process at once.
            
        Returns:
            List of embedding arrays.
        """
        embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_embeddings = self.encode(batch)
            if isinstance(batch_embeddings, np.ndarray):
                embeddings.extend([emb for emb in batch_embeddings])
            else:
                embeddings.extend(batch_embeddings)
        
        return embeddings