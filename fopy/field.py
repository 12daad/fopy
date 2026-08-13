
from enum import Enum

import numpy as np

class CoordType(str, Enum):
    CARTESIAN = "cartesian"
    SPHERICAL = "spherical"
    CYLINDRICAL = "cylindrical"
    

class Field:
    @classmethod
    def from_np(cls, 
                mat: np.ndarray,
                coord: tuple[np.ndarray, ...]) -> Field:
        pass
    
    def __init__(self, 
                 mat: np.ndarray,
                 coord: tuple[np.ndarray, ...], 
                 coord_type: CoordType) -> None:
        pass
    
    @property
    def coord(self) -> tuple[np.ndarray, ...]:
        pass
    
    @coord.setter
    def coord(self, value: tuple[np.ndarray, ...]) -> None:
        pass
    
    @property
    def mat(self) -> np.ndarray:
        pass
    
    @mat.setter
    def mat(self, value: np.ndarray) -> None:
        pass
    
    def at(self, coord: tuple[np.ndarray, ...]) -> np.ndarray:
        pass
    
