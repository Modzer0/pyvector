"""
Simple HTTP server for PyVector database operations.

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
import asyncio
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from typing import Dict, Any, Optional
import threading

from pyvector.core.vector_db import VectorDatabase
from pyvector.core.embeddings import EmbeddingProvider
from pyvector.exceptions import PyVectorError


class PyVectorHTTPHandler(BaseHTTPRequestHandler):
    """HTTP handler for PyVector operations."""
    
    def __init__(self, *args, database: Optional[VectorDatabase] = None, **kwargs):
        self.database = database
        super().__init__(*args, **kwargs)
    
    def do_GET(self):
        """Handle GET requests."""
        parsed_path = urlparse(self.path)
        
        if parsed_path.path == "/health":
            self._send_json_response({"status": "healthy"})
        elif parsed_path.path == "/info":
            if self.database:
                info = {
                    "vector_count": self.database.count(),
                    "dimension": self.database.dimension,
                    "index_type": self.database.index_type,
                    "embedding_model": self.database.embedding_provider.model_name
                }
                self._send_json_response(info)
            else:
                self._send_json_response({"error": "No database initialized"}, 400)
        else:
            self._send_json_response({"error": "Not found"}, 404)
    
    def do_POST(self):
        """Handle POST requests."""
        parsed_path = urlparse(self.path)
        content_length = int(self.headers['Content-Length'])
        post_data = self.rfile.read(content_length)
        
        try:
            data = json.loads(post_data.decode('utf-8'))
        except json.JSONDecodeError:
            self._send_json_response({"error": "Invalid JSON"}, 400)
            return
        
        try:
            if parsed_path.path == "/create_database":
                result = self._create_database(data)
            elif parsed_path.path == "/add_text":
                result = self._add_text(data)
            elif parsed_path.path == "/search_text":
                result = self._search_text(data)
            elif parsed_path.path == "/save_database":
                result = self._save_database(data)
            elif parsed_path.path == "/load_database":
                result = self._load_database(data)
            else:
                self._send_json_response({"error": "Endpoint not found"}, 404)
                return
            
            self._send_json_response(result)
            
        except Exception as e:
            self._send_json_response({"error": str(e)}, 500)
    
    def _create_database(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Create a new database."""
        dimension = data.get("dimension")
        index_type = data.get("index_type", "flat")
        embedding_model = data.get("embedding_model", "all-MiniLM-L6-v2")
        
        embedding_provider = EmbeddingProvider(embedding_model)
        self.server.database = VectorDatabase(
            dimension=dimension,
            embedding_provider=embedding_provider,
            index_type=index_type
        )
        
        return {
            "message": f"Created database with dimension {self.server.database.dimension}",
            "dimension": self.server.database.dimension,
            "index_type": index_type,
            "embedding_model": embedding_model
        }
    
    def _add_text(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Add text to database."""
        if not self.server.database:
            raise PyVectorError("No database initialized")
        
        text = data.get("text")
        metadata = data.get("metadata", {})
        
        if not text:
            raise PyVectorError("Text is required")
        
        vector_id = self.server.database.add_text(text, metadata)
        
        return {
            "vector_id": vector_id,
            "message": f"Added text with ID {vector_id}",
            "vector_count": self.server.database.count()
        }
    
    def _search_text(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Search for similar texts."""
        if not self.server.database:
            raise PyVectorError("No database initialized")
        
        query = data.get("query")
        k = data.get("k", 5)
        
        if not query:
            raise PyVectorError("Query is required")
        
        results = self.server.database.search_text(query, k)
        
        return {
            "query": query,
            "results": [
                {
                    "vector_id": vector_id,
                    "score": score,
                    "metadata": metadata
                }
                for vector_id, score, metadata in results
            ]
        }
    
    def _save_database(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Save database to disk."""
        if not self.server.database:
            raise PyVectorError("No database initialized")
        
        filepath = data.get("filepath")
        if not filepath:
            raise PyVectorError("Filepath is required")
        
        self.server.database.save(filepath)
        return {"message": f"Database saved to {filepath}"}
    
    def _load_database(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Load database from disk."""
        filepath = data.get("filepath")
        if not filepath:
            raise PyVectorError("Filepath is required")
        
        self.server.database = VectorDatabase.load(filepath)
        return {
            "message": f"Database loaded from {filepath}",
            "vector_count": self.server.database.count()
        }
    
    def _send_json_response(self, data: Dict[str, Any], status_code: int = 200):
        """Send JSON response."""
        self.send_response(status_code)
        self.send_header('Content-type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(json.dumps(data, indent=2).encode('utf-8'))


class PyVectorHTTPServer:
    """HTTP server for PyVector operations."""
    
    def __init__(self, host: str = "localhost", port: int = 8080):
        self.host = host
        self.port = port
        self.database: Optional[VectorDatabase] = None
        self.server: Optional[HTTPServer] = None
        self.server_thread: Optional[threading.Thread] = None
    
    def start(self):
        """Start the HTTP server."""
        def handler(*args, **kwargs):
            return PyVectorHTTPHandler(*args, database=self.database, **kwargs)
        
        self.server = HTTPServer((self.host, self.port), handler)
        self.server.database = self.database
        
        self.server_thread = threading.Thread(target=self.server.serve_forever)
        self.server_thread.daemon = True
        self.server_thread.start()
        
        print(f"PyVector server started at http://{self.host}:{self.port}")
        print("Available endpoints:")
        print("  GET  /health - Health check")
        print("  GET  /info - Database information")
        print("  POST /create_database - Create new database")
        print("  POST /add_text - Add text to database")
        print("  POST /search_text - Search for similar texts")
        print("  POST /save_database - Save database to disk")
        print("  POST /load_database - Load database from disk")
    
    def stop(self):
        """Stop the HTTP server."""
        if self.server:
            self.server.shutdown()
            self.server.server_close()
        if self.server_thread:
            self.server_thread.join()


def main():
    """Main entry point for the simple HTTP server."""
    import argparse
    
    parser = argparse.ArgumentParser(description="PyVector HTTP Server")
    parser.add_argument("--host", default="localhost", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8080, help="Port to bind to")
    
    args = parser.parse_args()
    
    server = PyVectorHTTPServer(args.host, args.port)
    
    try:
        server.start()
        print("Press Ctrl+C to stop the server")
        
        # Keep the main thread alive
        while True:
            import time
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\nShutting down server...")
        server.stop()
        print("Server stopped")


if __name__ == "__main__":
    main()