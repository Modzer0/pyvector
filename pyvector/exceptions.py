"""
Custom exceptions for PyVector.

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


class PyVectorError(Exception):
    """Base exception for PyVector operations."""
    pass


class VectorNotFoundError(PyVectorError):
    """Raised when a vector is not found in the database."""
    pass


class InvalidDimensionError(PyVectorError):
    """Raised when vector dimensions don't match."""
    pass


class EmbeddingError(PyVectorError):
    """Raised when embedding generation fails."""
    pass