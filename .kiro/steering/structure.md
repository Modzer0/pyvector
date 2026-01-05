# Project Structure

## Directory Organization

```
pyvector/
├── .kiro/                  # Kiro configuration and steering
│   └── steering/           # Project guidance documents
├── pyvector/               # Main package source code
│   ├── __init__.py         # Package initialization
│   ├── core/               # Core vector operations
│   ├── utils/              # Utility functions
│   └── exceptions.py       # Custom exceptions
├── tests/                  # Test suite
│   ├── __init__.py
│   ├── test_core/          # Tests for core functionality
│   └── test_utils/         # Tests for utilities
├── docs/                   # Documentation
│   ├── api/                # API documentation
│   └── examples/           # Usage examples
├── examples/               # Example scripts and notebooks
├── setup.py                # Package setup configuration
├── requirements.txt        # Production dependencies
├── requirements-dev.txt    # Development dependencies
├── README.md               # Project overview and setup
├── LICENSE                 # License file
└── .gitignore             # Git ignore patterns
```

## Naming Conventions

### Files and Directories
- Use **lowercase with underscores** for Python modules and packages
- Use **descriptive names** that clearly indicate purpose
- Test files should be prefixed with `test_`

### Code Structure
- **Classes**: PascalCase (e.g., `VectorProcessor`)
- **Functions/Methods**: snake_case (e.g., `calculate_distance`)
- **Constants**: UPPER_SNAKE_CASE (e.g., `DEFAULT_DIMENSION`)
- **Private methods**: Leading underscore (e.g., `_internal_method`)

## Package Organization

### Core Module (`pyvector/core/`)
- Primary vector operations and algorithms
- Main classes and data structures
- Performance-critical implementations

### Utils Module (`pyvector/utils/`)
- Helper functions and utilities
- Input validation and conversion
- Common mathematical operations

### Tests Structure
- Mirror the source code structure in tests/
- One test file per source module
- Group related tests in test classes

## Import Conventions

```python
# Standard library imports first
import os
import sys

# Third-party imports second
import numpy as np
import scipy

# Local imports last
from pyvector.core import Vector
from pyvector.utils import validate_input
```

## Documentation Standards

- **Docstrings**: Use Google-style docstrings for all public functions and classes
- **Type hints**: Include type annotations for function parameters and return values
- **Examples**: Include usage examples in docstrings where helpful

*Note: This structure will evolve as the project grows. Update this document to reflect actual organization patterns.*