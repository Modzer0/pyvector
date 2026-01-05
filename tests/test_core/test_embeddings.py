"""
Tests for embedding functionality.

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

import pytest
import numpy as np

from pyvector.core.embeddings import EmbeddingProvider
from pyvector.exceptions import EmbeddingError


class TestEmbeddingProvider:
    """Test cases for EmbeddingProvider class."""
    
    def test_embedding_provider_creation(self):
        """Test creating embedding provider."""
        provider = EmbeddingProvider()
        assert provider.model_name == "all-MiniLM-L6-v2"
        assert provider.dimension > 0
    
    def test_embedding_provider_custom_model(self):
        """Test creating embedding provider with custom model."""
        provider = EmbeddingProvider("custom-model")
        assert provider.model_name == "custom-model"
    
    def test_encode_single_text(self):
        """Test encoding single text."""
        provider = EmbeddingProvider()
        text = "This is a test sentence"
        
        embedding = provider.encode(text)
        
        assert isinstance(embedding, np.ndarray)
        assert len(embedding) == provider.dimension
        assert embedding.dtype == np.float32
    
    def test_encode_multiple_texts(self):
        """Test encoding multiple texts."""
        provider = EmbeddingProvider()
        texts = [
            "First test sentence",
            "Second test sentence",
            "Third test sentence"
        ]
        
        embeddings = provider.encode(texts)
        
        assert isinstance(embeddings, list)
        assert len(embeddings) == 3
        
        for embedding in embeddings:
            assert isinstance(embedding, np.ndarray)
            assert len(embedding) == provider.dimension
            assert embedding.dtype == np.float32
    
    def test_encode_batch(self):
        """Test batch encoding."""
        provider = EmbeddingProvider()
        texts = [f"Test sentence {i}" for i in range(10)]
        
        embeddings = provider.encode_batch(texts, batch_size=3)
        
        assert len(embeddings) == 10
        for embedding in embeddings:
            assert isinstance(embedding, np.ndarray)
            assert len(embedding) == provider.dimension
    
    def test_embedding_consistency(self):
        """Test that same text produces same embedding."""
        provider = EmbeddingProvider()
        text = "Consistent test text"
        
        embedding1 = provider.encode(text)
        embedding2 = provider.encode(text)
        
        # Should be identical (or very close for deterministic models)
        np.testing.assert_array_almost_equal(embedding1, embedding2, decimal=5)
    
    def test_different_texts_different_embeddings(self):
        """Test that different texts produce different embeddings."""
        provider = EmbeddingProvider()
        
        embedding1 = provider.encode("First text")
        embedding2 = provider.encode("Completely different text")
        
        # Should not be identical
        assert not np.array_equal(embedding1, embedding2)
    
    def test_embedding_normalization(self):
        """Test that embeddings are normalized."""
        provider = EmbeddingProvider()
        text = "Test text for normalization"
        
        embedding = provider.encode(text)
        norm = np.linalg.norm(embedding)
        
        # Should be close to 1.0 (normalized)
        assert abs(norm - 1.0) < 0.1
    
    def test_empty_text_handling(self):
        """Test handling of empty text."""
        provider = EmbeddingProvider()
        
        # Should not raise an error
        embedding = provider.encode("")
        assert isinstance(embedding, np.ndarray)
        assert len(embedding) == provider.dimension