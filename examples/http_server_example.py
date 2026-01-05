#!/usr/bin/env python3
"""
Example of running PyVector HTTP server.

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
import time
import requests
import json
from threading import Thread

# Add parent directory to path
sys.path.insert(0, '..')

from pyvector.simple_server import PyVectorHTTPServer


def test_server():
    """Test the HTTP server with some requests."""
    time.sleep(1)  # Wait for server to start
    
    base_url = "http://localhost:8080"
    
    try:
        # Test health endpoint
        response = requests.get(f"{base_url}/health")
        print(f"Health check: {response.json()}")
        
        # Create database
        response = requests.post(f"{base_url}/create_database", 
                               json={"dimension": 384, "index_type": "flat"})
        print(f"Create database: {response.json()}")
        
        # Add some texts
        texts = [
            "The quick brown fox jumps over the lazy dog",
            "Machine learning is a subset of artificial intelligence",
            "Vector databases enable semantic search capabilities"
        ]
        
        for text in texts:
            response = requests.post(f"{base_url}/add_text", 
                                   json={"text": text, "metadata": {"source": "example"}})
            print(f"Added text: {response.json()}")
        
        # Search for similar content
        response = requests.post(f"{base_url}/search_text", 
                               json={"query": "AI and machine learning", "k": 2})
        print(f"Search results: {json.dumps(response.json(), indent=2)}")
        
        # Get database info
        response = requests.get(f"{base_url}/info")
        print(f"Database info: {response.json()}")
        
    except requests.exceptions.ConnectionError:
        print("Could not connect to server")
    except Exception as e:
        print(f"Error testing server: {e}")


def main():
    print("PyVector HTTP Server Example")
    print("=" * 40)
    
    # Start server
    server = PyVectorHTTPServer("localhost", 8080)
    server.start()
    
    # Test the server in a separate thread
    test_thread = Thread(target=test_server)
    test_thread.start()
    test_thread.join()
    
    # Stop server
    server.stop()
    print("\nServer stopped")


if __name__ == "__main__":
    main()