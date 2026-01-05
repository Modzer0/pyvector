# Technology Stack

## Language & Runtime
- **Python 3.12+** - Primary development language
- Focus on compatibility with modern Python versions

## Build System & Dependencies
- **uv pip** - Package management
- **conda** - Package management and environment management
- **setuptools** - Build and distribution
- **requirements.txt** - Dependency specification

## Core Libraries (Planned)
- **NumPy** - Numerical computations and array operations
- **SciPy** - Scientific computing utilities
- **pytest** - Testing framework
- **black** - Code formatting
- **flake8** - Linting

## Development Tools
- **Virtual environments** (venv/conda) for isolation
- **Git** for version control
- **GitHub Actions** for CI/CD (planned)

## Common Commands

### Setup
```bash
#enter virtual enviornment
conda activate pyvector

# Install dependencies
pip install -r requirements.txt
pip install -e .  # Install in development mode
```

### Development
```bash
# Run tests
pytest

# Format code
black .

# Lint code
flake8 .

# Build package
python setup.py sdist bdist_wheel
```

### Testing
```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=pyvector

# Run specific test file
pytest tests/test_vectors.py
```

# Always work in this virtual environment
```bash
conda activate pyvector
```

## MCP Server Startup

### Quick Start
```bash
# Start MCP server with connection details
python start_mcp_server.py

# Force HTTP mode (useful for testing)
python start_mcp_server.py --http

# Custom configuration
python start_mcp_server.py --http --host 0.0.0.0 --port 9000 --verbose
```

### MCP Client Configuration
The startup script will display the exact configuration needed for your MCP client:

```json
{
  "mcpServers": {
    "pyvector": {
      "command": "python",
      "args": ["start_mcp_server.py"],
      "cwd": "/path/to/pyvector"
    }
  }
}
```

*Note: Update this document as the actual tech stack is implemented and build processes are established.*