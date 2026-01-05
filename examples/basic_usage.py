#!/usr/bin/env python3
"""
Basic usage example for PyVector.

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

from pyvector import VectorDatabase

def main():
    print("PyVector Basic Usage Example")
    print("=" * 40)
    
    # Create a vector database
    print("Creating vector database...")
    db = VectorDatabase()
    print(f"✓ Database created with dimension {db.dimension}")
    
    # Add some sample texts
    print("\nAdding sample texts...")
    texts = [
        "The quick brown fox jumps over the lazy dog",
        "Machine learning is a subset of artificial intelligence",
        "Vector databases enable semantic search capabilities",
        "Python is a popular programming language for data science",
        "Natural language processing helps computers understand text"
    ]
    
    for i, text in enumerate(texts):
        vector_id = db.add_text(text, metadata={"source": f"example_{i}"})
        print(f"  Added: '{text[:50]}...' (ID: {vector_id})")
    
    print(f"\n✓ Database now contains {db.count()} vectors")
    
    # Search for similar content
    print("\nSearching for similar content...")
    queries = [
        "AI and machine learning",
        "programming languages",
        "text processing"
    ]
    
    for query in queries:
        print(f"\nQuery: '{query}'")
        results = db.search_text(query, k=3)
        
        for i, (vector_id, score, metadata) in enumerate(results, 1):
            text = metadata.get('text', 'No text')[:60] + '...'
            source = metadata.get('source', 'unknown')
            print(f"  {i}. Score: {score:.4f} | Source: {source}")
            print(f"     Text: {text}")
    
    # Save and load example
    print("\nSaving database...")
    db.save("example_db")
    print("✓ Database saved to 'example_db'")
    
    print("\nLoading database...")
    loaded_db = VectorDatabase.load("example_db")
    print(f"✓ Database loaded with {loaded_db.count()} vectors")
    
    print("\n🎉 Example completed successfully!")


if __name__ == "__main__":
    main()