"""
MCP server implementation for PyVector database.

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

import asyncio
import json
from typing import Any, Dict, List, Optional

# Try to import MCP dependencies
try:
    from mcp.server import Server
    from mcp.server.models import InitializationOptions
    from mcp.server.stdio import stdio_server
    from mcp.types import Tool, TextContent
    from pydantic import BaseModel
    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False
    # Fallback types for when MCP is not available
    Server = None
    BaseModel = object
    TextContent = object  # Add this fallback

from pyvector.core.vector_db import VectorDatabase
from pyvector.core.embeddings import EmbeddingProvider
from pyvector.exceptions import PyVectorError


class VectorSearchArgs(BaseModel):
    """Arguments for vector search."""
    query: str
    k: Optional[int] = 5


class AddTextArgs(BaseModel):
    """Arguments for adding text."""
    text: str
    metadata: Optional[Dict[str, Any]] = None


class AddVectorArgs(BaseModel):
    """Arguments for adding vector."""
    vector: List[float]
    metadata: Optional[Dict[str, Any]] = None


class DeleteVectorArgs(BaseModel):
    """Arguments for deleting vector."""
    vector_id: int


class SaveDatabaseArgs(BaseModel):
    """Arguments for saving database."""
    filepath: str


class LoadDatabaseArgs(BaseModel):
    """Arguments for loading database."""
    filepath: str


class PyVectorMCPServer:
    """MCP server for PyVector database operations."""
    
    def __init__(self):
        if not MCP_AVAILABLE:
            raise ImportError("MCP package not available. Install with: pip install mcp")
        
        self.server = Server("pyvector")
        self.database: Optional[VectorDatabase] = None
        self._setup_handlers()
    
    def _setup_handlers(self):
        """Set up MCP server handlers."""
        
        @self.server.list_tools()
        async def handle_list_tools() -> List[Tool]:
            """List available tools."""
            return [
                Tool(
                    name="create_database",
                    description="Create a new vector database",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "dimension": {
                                "type": "integer",
                                "description": "Vector dimension (optional, inferred from embedding model if not provided)"
                            },
                            "index_type": {
                                "type": "string",
                                "enum": ["flat", "ivf", "hnsw"],
                                "default": "flat",
                                "description": "Type of FAISS index to use"
                            },
                            "embedding_model": {
                                "type": "string",
                                "default": "all-MiniLM-L6-v2",
                                "description": "Sentence transformer model name"
                            }
                        }
                    }
                ),
                Tool(
                    name="add_text",
                    description="Add text to the vector database",
                    inputSchema=AddTextArgs.model_json_schema()
                ),
                Tool(
                    name="add_vector",
                    description="Add a vector directly to the database",
                    inputSchema=AddVectorArgs.model_json_schema()
                ),
                Tool(
                    name="search_text",
                    description="Search for similar texts using a text query",
                    inputSchema=VectorSearchArgs.model_json_schema()
                ),
                Tool(
                    name="search_vector",
                    description="Search for similar vectors using a vector query",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "vector": {
                                "type": "array",
                                "items": {"type": "number"},
                                "description": "Query vector"
                            },
                            "k": {
                                "type": "integer",
                                "default": 5,
                                "description": "Number of results to return"
                            }
                        },
                        "required": ["vector"]
                    }
                ),
                Tool(
                    name="delete_vector",
                    description="Delete a vector from the database",
                    inputSchema=DeleteVectorArgs.model_json_schema()
                ),
                Tool(
                    name="get_database_info",
                    description="Get information about the current database",
                    inputSchema={"type": "object", "properties": {}}
                ),
                Tool(
                    name="save_database",
                    description="Save the database to disk",
                    inputSchema=SaveDatabaseArgs.model_json_schema()
                ),
                Tool(
                    name="load_database",
                    description="Load a database from disk",
                    inputSchema=LoadDatabaseArgs.model_json_schema()
                ),
            ]
        
        @self.server.call_tool()
        async def handle_call_tool(name: str, arguments: Dict[str, Any]) -> List[TextContent]:
            """Handle tool calls."""
            try:
                if name == "create_database":
                    return await self._create_database(arguments)
                elif name == "add_text":
                    return await self._add_text(AddTextArgs(**arguments))
                elif name == "add_vector":
                    return await self._add_vector(AddVectorArgs(**arguments))
                elif name == "search_text":
                    return await self._search_text(VectorSearchArgs(**arguments))
                elif name == "search_vector":
                    return await self._search_vector(arguments)
                elif name == "delete_vector":
                    return await self._delete_vector(DeleteVectorArgs(**arguments))
                elif name == "get_database_info":
                    return await self._get_database_info()
                elif name == "save_database":
                    return await self._save_database(SaveDatabaseArgs(**arguments))
                elif name == "load_database":
                    return await self._load_database(LoadDatabaseArgs(**arguments))
                else:
                    return [TextContent(type="text", text=f"Unknown tool: {name}")]
            
            except Exception as e:
                return [TextContent(type="text", text=f"Error: {str(e)}")]
    
    async def _create_database(self, arguments: Dict[str, Any]) -> List[TextContent]:
        """Create a new vector database."""
        dimension = arguments.get("dimension")
        index_type = arguments.get("index_type", "flat")
        embedding_model = arguments.get("embedding_model", "all-MiniLM-L6-v2")
        
        embedding_provider = EmbeddingProvider(embedding_model)
        self.database = VectorDatabase(
            dimension=dimension,
            embedding_provider=embedding_provider,
            index_type=index_type
        )
        
        return [TextContent(
            type="text",
            text=f"Created vector database with dimension {self.database.dimension}, "
                 f"index type '{index_type}', and embedding model '{embedding_model}'"
        )]
    
    async def _add_text(self, args: AddTextArgs) -> List[TextContent]:
        """Add text to the database."""
        if not self.database:
            return [TextContent(type="text", text="No database created. Use create_database first.")]
        
        vector_id = self.database.add_text(args.text, args.metadata)
        return [TextContent(
            type="text",
            text=f"Added text with ID {vector_id}. Database now contains {self.database.count()} vectors."
        )]
    
    async def _add_vector(self, args: AddVectorArgs) -> List[TextContent]:
        """Add vector to the database."""
        if not self.database:
            return [TextContent(type="text", text="No database created. Use create_database first.")]
        
        import numpy as np
        vector = np.array(args.vector, dtype=np.float32)
        vector_id = self.database.add_vector(vector, args.metadata)
        
        return [TextContent(
            type="text",
            text=f"Added vector with ID {vector_id}. Database now contains {self.database.count()} vectors."
        )]
    
    async def _search_text(self, args: VectorSearchArgs) -> List[TextContent]:
        """Search for similar texts."""
        if not self.database:
            return [TextContent(type="text", text="No database created. Use create_database first.")]
        
        results = self.database.search_text(args.query, args.k)
        
        if not results:
            return [TextContent(type="text", text="No results found.")]
        
        response = f"Found {len(results)} results for query: '{args.query}'\n\n"
        for i, (vector_id, score, metadata) in enumerate(results, 1):
            response += f"{i}. ID: {vector_id}, Score: {score:.4f}\n"
            if "text" in metadata:
                response += f"   Text: {metadata['text'][:100]}{'...' if len(metadata['text']) > 100 else ''}\n"
            if metadata:
                response += f"   Metadata: {json.dumps({k: v for k, v in metadata.items() if k != 'text'}, indent=2)}\n"
            response += "\n"
        
        return [TextContent(type="text", text=response)]
    
    async def _search_vector(self, arguments: Dict[str, Any]) -> List[TextContent]:
        """Search for similar vectors."""
        if not self.database:
            return [TextContent(type="text", text="No database created. Use create_database first.")]
        
        import numpy as np
        query_vector = np.array(arguments["vector"], dtype=np.float32)
        k = arguments.get("k", 5)
        
        results = self.database.search_vector(query_vector, k)
        
        if not results:
            return [TextContent(type="text", text="No results found.")]
        
        response = f"Found {len(results)} results for vector query\n\n"
        for i, (vector_id, score, metadata) in enumerate(results, 1):
            response += f"{i}. ID: {vector_id}, Score: {score:.4f}\n"
            if metadata:
                response += f"   Metadata: {json.dumps(metadata, indent=2)}\n"
            response += "\n"
        
        return [TextContent(type="text", text=response)]
    
    async def _delete_vector(self, args: DeleteVectorArgs) -> List[TextContent]:
        """Delete a vector from the database."""
        if not self.database:
            return [TextContent(type="text", text="No database created. Use create_database first.")]
        
        self.database.delete_vector(args.vector_id)
        return [TextContent(
            type="text",
            text=f"Deleted vector with ID {args.vector_id}. Database now contains {self.database.count()} vectors."
        )]
    
    async def _get_database_info(self) -> List[TextContent]:
        """Get database information."""
        if not self.database:
            return [TextContent(type="text", text="No database created.")]
        
        info = {
            "vector_count": self.database.count(),
            "dimension": self.database.dimension,
            "index_type": self.database.index_type,
            "embedding_model": self.database.embedding_provider.model_name
        }
        
        return [TextContent(
            type="text",
            text=f"Database Info:\n{json.dumps(info, indent=2)}"
        )]
    
    async def _save_database(self, args: SaveDatabaseArgs) -> List[TextContent]:
        """Save database to disk."""
        if not self.database:
            return [TextContent(type="text", text="No database created. Use create_database first.")]
        
        self.database.save(args.filepath)
        return [TextContent(type="text", text=f"Database saved to {args.filepath}")]
    
    async def _load_database(self, args: LoadDatabaseArgs) -> List[TextContent]:
        """Load database from disk."""
        self.database = VectorDatabase.load(args.filepath)
        return [TextContent(
            type="text",
            text=f"Database loaded from {args.filepath}. Contains {self.database.count()} vectors."
        )]


async def main():
    """Main entry point for the MCP server."""
    if not MCP_AVAILABLE:
        print("Error: MCP package not available.")
        print("Install with: pip install mcp")
        print("Or use the HTTP server: python -m pyvector.simple_server")
        return
    
    server_instance = PyVectorMCPServer()
    
    async with stdio_server() as (read_stream, write_stream):
        await server_instance.server.run(
            read_stream,
            write_stream,
            InitializationOptions(
                server_name="pyvector",
                server_version="0.1.0",
                capabilities=server_instance.server.get_capabilities(
                    notification_options=None,
                    experimental_capabilities=None,
                ),
            ),
        )


if __name__ == "__main__":
    asyncio.run(main())