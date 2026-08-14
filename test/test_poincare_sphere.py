import unittest
from unittest.mock import patch
import matplotlib.pyplot as plt
import numpy as np
from numpy.testing import assert_array_almost_equal, assert_array_equal
from fopy.pol_tool.poincare_sphere import *


class TestPoincareSphere(unittest.TestCase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.psphere = PSphere()
        
    def test_plot_points(self):
        ex = 0
        ey = 1
        x, y, z = self.psphere.add_points(ex, ey)
        assert_array_equal(x, -1)
        assert_array_equal(y, 0)
        assert_array_equal(z, 0)
        
        ex = 1
        ey = 1
        x, y, z = self.psphere.add_points(ex, ey)
        assert_array_equal(x, 0)
        assert_array_equal(y, 1)
        assert_array_equal(z, 0)
        
        ex = 1
        ey = 1j
        x, y, z = self.psphere.add_points(ex, ey)
        assert_array_equal(x, 0)
        assert_array_equal(y, 0)
        assert_array_equal(z, 1)
        
        self.psphere.plot()

    def test_plt_import(self):
        # TODO
        pass
                