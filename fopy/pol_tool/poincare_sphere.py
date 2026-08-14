
import logging
logger = logging.getLogger(__name__)

import numpy as np

plt_imported = False
try:
    import matplotlib.pyplot as plt
    plt_imported = True
except ImportError:
    logger.warning("matplotlib is not installed. "
                   "Plotting function is limited")

from .pol_tool import (
    Mat,
    as_stokes,
)

class PSphere:
    def __init__(self):
        self.ax: plt.Axes3D = None
        self.x = []
        self.y = []
        self.z = []
        
    def add_points(self, *vec: Mat) -> tuple[Mat, Mat, Mat]:
        s0, s1, s2, s3 = as_stokes(*vec)
        x = s1 / s0
        y = s2 / s0
        z = s3 / s0
        self.x.append(x)
        self.y.append(y)
        self.z.append(z)
        return x, y, z
    
    def plot(self, 
             n_samples: int = 128, 
             new_figure: bool = False
        ) -> plt.Axes | None:
        if not plt_imported:
            logger.warning("matplotlib is not installed. "
                               "Plotting function is limited")
            return 
            
        if self.ax is None or new_figure:
            self.ax = plt.figure().add_subplot(111, projection='3d')
        else:
            self.ax.clear()
        
        self._create_sphere(radius=1, n_samples=n_samples)
        self._create_points(self.x, self.y, self.z)
        self.ax.set_xlabel('S1/S0')
        self.ax.set_ylabel('S2/S0')
        self.ax.set_zlabel('S3/S0')
        self.ax.set_title('Poincare Sphere')
        return self.ax

    def _create_sphere(self, radius: float, n_samples: int) -> None:
        theta = np.linspace(0, np.pi, n_samples)
        phi = np.linspace(0, 2 * np.pi, n_samples)
        theta, phi = np.meshgrid(theta, phi)
        x = radius * np.sin(theta) * np.cos(phi)
        y = radius * np.sin(theta) * np.sin(phi)
        z = radius * np.cos(theta)
        self.ax.plot_surface(x, y, z, color='lightblue', alpha=0.7)

    def _create_points(self, *xyz) -> None:
        self.ax.scatter(*xyz, c="red", s=20)