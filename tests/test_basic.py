#!/usr/bin/env python3
"""
Basic test to verify PyVector installation and functionality.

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

import sys
import numpy as np
import pytest

def test_imports():
    """Test that all modules can be imported."""
    from pyvector import VectorDatabase, EmbeddingProvider
    assert VectorDatabase is not None
    assert EmbeddingProvider is not None


def test_basic_functionality():
    """Test basic vector database functionality."""
    from pyvector import VectorDatabase
    
    # Create database
    db = VectorDatabase()
    assert db.dimension > 0
    
    # Add some texts
    id1 = db.add_text("The quick brown fox jumps over the lazy dog")
    id2 = db.add_text("Machine learning is a subset of artificial intelligence")
    id3 = db.add_text("Vector databases enable semantic search capabilities")
    
    assert id1 == 0
    assert id2 == 1
    assert id3 == 2
    assert db.count() == 3
    
    # Search for similar content
    results = db.search_text("AI and machine learning", k=2)
    assert len(results) == 2
    
    for vector_id, score, metadata in results:
        assert isinstance(vector_id, int)
        assert isinstance(score, float)
        assert isinstance(metadata, dict)
        assert 'text' in metadata


def test_vector_operations():
    """Test direct vector operations."""
    from pyvector import VectorDatabase
    import numpy as np
    
    # Create database with known dimension
    db = VectorDatabase(dimension=384)
    
    # Add a random vector
    random_vector = np.random.rand(384).astype(np.float32)
    vector_id = db.add_vector(random_vector, metadata={"type": "random"})
    
    assert vector_id == 0
    
    # Search with similar vector
    query_vector = random_vector + np.random.rand(384) * 0.1
    results = db.search_vector(query_vector, k=1)
    
    assert len(results) == 1
    found_id, score, metadata = results[0]
    assert found_id == vector_id
    assert score > 0.5  # Should be quite similar


def test_save_load():
    """Test database persistence."""
    from pyvector import VectorDatabase
    import tempfile
    import os
    
    # Create and populate database
    db = VectorDatabase()
    db.add_text("Test text for persistence")
    
    # Save to temporary file
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        filepath = tmp.name
    
    try:
        db.save(filepath)
        
        # Load database
        loaded_db = VectorDatabase.load(filepath)
        
        assert loaded_db.count() == db.count()
        assert loaded_db.dimension == db.dimension
        
    finally:
        # Clean up
        for ext in ['.index', '.config']:
            try:
                os.unlink(filepath + ext)
            except FileNotFoundError:
                pass


if __name__ == "__main__":
    pytest.main([__file__])