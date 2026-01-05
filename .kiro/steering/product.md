# Product Overview

## PyVector

PyVector is a lightweight vector database implementation designed for local LLM applications and semantic search use cases.

## Purpose

This library provides:
- **Lightweight vector database** with minimal dependencies
- **Semantic search capabilities** using text embeddings
- **HTTP server interface** for easy integration
- **MCP server support** for LLM tool integration
- **Fallback implementations** ensuring compatibility across environments
- **Persistent storage** with save/load functionality

## Key Features

- **Graceful degradation**: Works with minimal dependencies (NumPy + Pydantic)
- **Optional enhancements**: Better performance with FAISS and sentence-transformers
- **Multiple interfaces**: Python API, HTTP server, and MCP server
- **Production ready**: Proper error handling, logging, and testing

## Target Users

- **LLM application developers** building local AI tools
- **Data scientists** needing lightweight vector search
- **Researchers** working with semantic similarity
- **Developers** integrating vector search into applications

## Use Cases

- **Document similarity search** in knowledge bases
- **Semantic search** for content discovery  
- **LLM context retrieval** using MCP protocol
- **Prototype vector databases** for development
- **Local AI applications** without cloud dependencies

## Architecture Highlights

- **Modular design** with core, server, and utility components
- **Fallback implementations** for missing optional dependencies
- **Clean separation** between storage, indexing, and embedding layers
- **Extensible** for additional embedding providers and index types