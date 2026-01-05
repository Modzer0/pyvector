"""
Input validation utilities.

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

from typing import Union, List
import numpy as np

from pyvector.exceptions import InvalidDimensionError


def validate_vector(vector: Union[np.ndarray, List[float]], expected_dimension: int) -> np.ndarray:
    """Validate and convert vector to numpy array.
    
    Args:
        vector: Input vector as numpy array or list.
        expected_dimension: Expected vector dimension.
        
    Returns:
        Validated numpy array.
        
    Raises:
        InvalidDimensionError: If vector dimension doesn't match expected.
    """
    if isinstance(vector, list):
        vector = np.array(vector, dtype=np.float32)
    
    if len(vector) != expected_dimension:
        raise InvalidDimensionError(
            f"Vector dimension {len(vector)} doesn't match expected dimension {expected_dimension}"
        )
    
    return vector


def validate_dimension(dimension: int) -> None:
    """Validate vector dimension.
    
    Args:
        dimension: Vector dimension to validate.
        
    Raises:
        InvalidDimensionError: If dimension is invalid.
    """
    if dimension <= 0:
        raise InvalidDimensionError(f"Dimension must be positive, got {dimension}")
    
    if dimension > 10000:  # Reasonable upper limit
        raise InvalidDimensionError(f"Dimension {dimension} is too large (max 10000)")