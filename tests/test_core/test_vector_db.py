"""
Tests for vector database functionality.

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
import tempfile
import os

from pyvector.core.vector_db import VectorDatabase
from pyvector.exceptions import InvalidDimensionError, VectorNotFoundError


class TestVectorDatabase:
    """Test cases for VectorDatabase class."""
    
    def test_database_creation(self):
        """Test database creation with default parameters."""
        db = VectorDatabase()
        assert db.dimension > 0
        assert db.count() == 0
    
    def test_database_creation_with_dimension(self):
        """Test database creation with specific dimension."""
        db = VectorDatabase(dimension=512)
        assert db.dimension == 512
        assert db.count() == 0
    
    def test_add_text(self):
        """Test adding text to database."""
        db = VectorDatabase()
        text = "Test text for vector database"
        vector_id = db.add_text(text)
        
        assert vector_id == 0
        assert db.count() == 1
    
    def test_add_multiple_texts(self):
        """Test adding multiple texts."""
        db = VectorDatabase()
        texts = [
            "First test text",
            "Second test text", 
            "Third test text"
        ]
        
        ids = []
        for text in texts:
            vector_id = db.add_text(text)
            ids.append(vector_id)
        
        assert ids == [0, 1, 2]
        assert db.count() == 3
    
    def test_add_vector_direct(self):
        """Test adding vector directly."""
        db = VectorDatabase(dimension=384)
        vector = np.random.rand(384).astype(np.float32)
        
        vector_id = db.add_vector(vector)
        assert vector_id == 0
        assert db.count() == 1
    
    def test_add_vector_wrong_dimension(self):
        """Test adding vector with wrong dimension."""
        db = VectorDatabase(dimension=384)
        vector = np.random.rand(256).astype(np.float32)  # Wrong dimension
        
        with pytest.raises(InvalidDimensionError):
            db.add_vector(vector)
    
    def test_search_text(self):
        """Test text search functionality."""
        db = VectorDatabase()
        
        # Add some texts
        db.add_text("Machine learning and artificial intelligence")
        db.add_text("Natural language processing")
        db.add_text("Computer vision and image recognition")
        
        # Search for similar content
        results = db.search_text("AI and ML", k=2)
        
        assert len(results) == 2
        for vector_id, score, metadata in results:
            assert isinstance(vector_id, int)
            assert isinstance(score, float)
            assert isinstance(metadata, dict)
            assert 'text' in metadata
    
    def test_search_vector(self):
        """Test vector search functionality."""
        db = VectorDatabase(dimension=384)
        
        # Add a vector
        original_vector = np.random.rand(384).astype(np.float32)
        vector_id = db.add_vector(original_vector)
        
        # Search with similar vector
        query_vector = original_vector + np.random.rand(384) * 0.1
        results = db.search_vector(query_vector, k=1)
        
        assert len(results) == 1
        found_id, score, metadata = results[0]
        assert found_id == vector_id
        assert score > 0.5  # Should be quite similar
    
    def test_search_empty_database(self):
        """Test search on empty database."""
        db = VectorDatabase()
        results = db.search_text("test query", k=5)
        assert len(results) == 0
    
    def test_delete_vector(self):
        """Test vector deletion."""
        db = VectorDatabase()
        
        # Add a text
        vector_id = db.add_text("Test text to delete")
        assert db.count() == 1
        
        # Delete the vector
        db.delete_vector(vector_id)
        # Note: count might not decrease due to FAISS limitations
        # but metadata should be removed
        
        with pytest.raises(VectorNotFoundError):
            db.get_vector(vector_id)
    
    def test_delete_nonexistent_vector(self):
        """Test deleting non-existent vector."""
        db = VectorDatabase()
        
        with pytest.raises(VectorNotFoundError):
            db.delete_vector(999)
    
    def test_save_and_load(self):
        """Test database persistence."""
        # Create and populate database
        db = VectorDatabase()
        db.add_text("Test text for persistence")
        original_count = db.count()
        original_dimension = db.dimension
        
        # Save to temporary file
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            filepath = tmp.name
        
        try:
            db.save(filepath)
            
            # Load database
            loaded_db = VectorDatabase.load(filepath)
            
            assert loaded_db.count() == original_count
            assert loaded_db.dimension == original_dimension
            
        finally:
            # Clean up
            for ext in ['.index', '.config']:
                try:
                    os.unlink(filepath + ext)
                except FileNotFoundError:
                    pass
    
    def test_metadata_storage(self):
        """Test metadata storage and retrieval."""
        db = VectorDatabase()
        
        metadata = {"source": "test", "category": "example", "id": 123}
        vector_id = db.add_text("Test text with metadata", metadata=metadata)
        
        # Search should return metadata
        results = db.search_text("test", k=1)
        assert len(results) == 1
        
        found_id, score, found_metadata = results[0]
        assert found_id == vector_id
        assert found_metadata["source"] == "test"
        assert found_metadata["category"] == "example"
        assert found_metadata["id"] == 123
        assert found_metadata["text"] == "Test text with metadata"