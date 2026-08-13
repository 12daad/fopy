import unittest
import numpy as np
from numpy.testing import assert_array_almost_equal, assert_array_equal
from fopy.pol_tool.pol_tool import *  # 假设你的代码在 polarization.py 中


class TestJonesStokesConversion(unittest.TestCase):
    """测试琼斯矢量和斯托克斯矢量之间的转换"""

    def test_horizontal_polarization(self):
        """测试水平偏振：Ex=1, Ey=0"""
        ex = np.array([1.0])
        ey = np.array([0.0])

        s0, s1, s2, s3 = jones2stokes(ex, ey)

        # 水平偏振的 Stokes 参数
        assert_array_almost_equal(s0, 1.0)
        assert_array_almost_equal(s1, 1.0)
        assert_array_almost_equal(s2, 0.0)
        assert_array_almost_equal(s3, 0.0)

        # 转换回 Jones 矢量
        ex2, ey2 = stokes2jones(s0, s1, s2, s3)
        assert_array_almost_equal(ex2, 1.0)
        assert_array_almost_equal(ey2, 0.0)

    def test_vertical_polarization(self):
        """测试垂直偏振：Ex=0, Ey=1"""
        ex = np.array([0.0])
        ey = np.array([1.0])

        s0, s1, s2, s3 = jones2stokes(ex, ey)

        assert_array_almost_equal(s0, 1.0)
        assert_array_almost_equal(s1, -1.0)
        assert_array_almost_equal(s2, 0.0)
        assert_array_almost_equal(s3, 0.0)

        # 转换回 Jones 矢量
        ex2, ey2 = stokes2jones(s0, s1, s2, s3)
        assert_array_almost_equal(ex2, 0.0)
        assert_array_almost_equal(ey2, 1.0)

    def test_diagonal_polarization(self):
        """测试45°偏振：Ex=1, Ey=1（归一化）"""
        ex = np.array([1.0 / np.sqrt(2)])
        ey = np.array([1.0 / np.sqrt(2)])

        s0, s1, s2, s3 = jones2stokes(ex, ey)

        assert_array_almost_equal(s0, 1.0)
        assert_array_almost_equal(s1, 0.0)
        assert_array_almost_equal(s2, 1.0)
        assert_array_almost_equal(s3, 0.0)

    def test_right_circular_polarization(self):
        """测试右旋圆偏振：Ex=1, Ey=-1j（归一化）"""
        ex = np.array([1.0 / np.sqrt(2)])
        ey = np.array([1j / np.sqrt(2)])

        s0, s1, s2, s3 = jones2stokes(ex, ey)

        assert_array_almost_equal(s0, 1.0)
        assert_array_almost_equal(s1, 0.0)
        assert_array_almost_equal(s2, 0.0)
        assert_array_almost_equal(s3, 1.0)

        # 转换回 Jones 矢量
        ex2, ey2 = stokes2jones(s0, s1, s2, s3)
        # 由于相位不确定性，只比较幅度
        assert_array_almost_equal(np.abs(ex2), np.abs(ex))
        assert_array_almost_equal(np.abs(ey2), np.abs(ey))

    def test_left_circular_polarization(self):
        """测试左旋圆偏振：Ex=1, Ey=1j（归一化）"""
        ex = np.array([1.0 / np.sqrt(2)])
        ey = np.array([-1j / np.sqrt(2)])

        s0, s1, s2, s3 = jones2stokes(ex, ey)

        assert_array_almost_equal(s0, 1.0)
        assert_array_almost_equal(s1, 0.0)
        assert_array_almost_equal(s2, 0.0)
        assert_array_almost_equal(s3, -1.0)

    def test_array_conversion(self):
        """测试数组形式的批量转换"""
        # 创建多个偏振态
        ex = np.array([1.0, 0.0, 1.0 / np.sqrt(2)])
        ey = np.array([0.0, 1.0, 1.0 / np.sqrt(2)])

        s0, s1, s2, s3 = jones2stokes(ex, ey)

        # 验证形状
        self.assertEqual(s0.shape, (3,))
        self.assertEqual(s1.shape, (3,))
        self.assertEqual(s2.shape, (3,))
        self.assertEqual(s3.shape, (3,))

        # 验证 S0 应该为1（归一化）
        assert_array_almost_equal(s0, np.ones(3))

        # 转换回来
        ex2, ey2 = stokes2jones(s0, s1, s2, s3)
        # 由于相位不确定性，只验证幅度
        assert_array_almost_equal(np.abs(ex2), np.abs(ex))
        assert_array_almost_equal(np.abs(ey2), np.abs(ey))

    def test_stokes2jones_edge_cases(self):
        """测试 stokes2jones 的边界情况"""
        # 完全非偏振光（实际上不存在完全非偏振的 Jones 矢量）
        # 这里只测试数值稳定性
        s0 = np.array([1.0])
        s1 = np.array([0.0])
        s2 = np.array([0.0])
        s3 = np.array([0.0])

        ex, ey = stokes2jones(s0, s1, s2, s3)
        # 应该能正常返回，不抛出异常
        self.assertEqual(ex.shape, (1,))
        self.assertEqual(ey.shape, (1,))


class TestPolarizationParameters(unittest.TestCase):
    """测试偏振参数计算"""

    def setUp(self):
        """准备测试数据：各种偏振态"""
        # 水平偏振
        self.h_ex = np.array([1.0])
        self.h_ey = np.array([0.0])

        # 垂直偏振
        self.v_ex = np.array([0.0])
        self.v_ey = np.array([1.0])

        # 45° 线偏振
        self.d_ex = np.array([1.0 / np.sqrt(2)])
        self.d_ey = np.array([1.0 / np.sqrt(2)])

        # 右旋圆偏振
        self.r_ex = np.array([1.0 / np.sqrt(2)])
        self.r_ey = np.array([-1j / np.sqrt(2)])

        # 混合偏振（部分偏振）
        self.p_ex = np.array([1.0])
        self.p_ey = np.array([0.5])

    def test_dolp(self):
        """测试线偏振度 DoLP"""
        # 水平偏振：DoLP = 1
        dolp_val = dolp(self.h_ex, self.h_ey)
        assert_array_almost_equal(dolp_val, 1.0)

        # 垂直偏振：DoLP = 1
        dolp_val = dolp(self.v_ex, self.v_ey)
        assert_array_almost_equal(dolp_val, 1.0)

        # 45° 线偏振：DoLP = 1
        dolp_val = dolp(self.d_ex, self.d_ey)
        assert_array_almost_equal(dolp_val, 1.0)

        # 右旋圆偏振：DoLP = 0
        dolp_val = dolp(self.r_ex, self.r_ey)
        assert_array_almost_equal(dolp_val, 0.0)

    def test_docp(self):
        """测试圆偏振度 DoCP"""
        # 水平偏振：DoCP = 0
        docp_val = docp(self.h_ex, self.h_ey)
        assert_array_almost_equal(docp_val, 0.0)

        # 右旋圆偏振：DoCP = 1
        docp_val = docp(self.r_ex, self.r_ey)
        assert_array_almost_equal(docp_val, 1.0)

    def test_aop(self):
        """测试偏振角 AoP"""
        # 水平偏振：AoP = 0
        aop_val = aop(self.h_ex, self.h_ey)
        assert_array_almost_equal(aop_val, 0.0)

        # 垂直偏振：AoP = π/2（或 -π/2）
        aop_val = aop(self.v_ex, self.v_ey)
        assert_array_almost_equal(np.abs(aop_val), np.pi / 2)

        # 45° 偏振：AoP = π/4
        aop_val = aop(self.d_ex, self.d_ey)
        assert_array_almost_equal(aop_val, np.pi / 4)

    def test_dop(self):
        """测试总偏振度 DoP"""
        # 完全偏振光：DoP = 1
        dop_val = dop(self.h_ex, self.h_ey)
        assert_array_almost_equal(dop_val, 1.0)

        dop_val = dop(self.r_ex, self.r_ey)
        assert_array_almost_equal(dop_val, 1.0)


    def test_parameter_consistency(self):
        """测试偏振参数之间的物理一致性"""
        # DoP^2 = DoLP^2 + DoCP^2（对于完全偏振光）
        dolp_val = dolp(self.d_ex, self.d_ey)
        docp_val = docp(self.d_ex, self.d_ey)
        dop_val = dop(self.d_ex, self.d_ey)

        # 对于线偏振光，DoP = DoLP
        assert_array_almost_equal(dop_val, dolp_val)

        # 对于圆偏振光，DoP = DoCP
        dop_val = dop(self.r_ex, self.r_ey)
        docp_val = docp(self.r_ex, self.r_ey)
        assert_array_almost_equal(dop_val, docp_val)

    def test_array_polarization_parameters(self):
        """测试数组形式的偏振参数计算"""
        # 创建混合偏振态数组
        ex = np.array([1.0, 0.0, 1.0 / np.sqrt(2)])
        ey = np.array([0.0, 1.0, 1.0 / np.sqrt(2)])

        dolp_val = dolp(ex, ey)
        docp_val = docp(ex, ey)
        aop_val = aop(ex, ey)
        dop_val = dop(ex, ey)

        self.assertEqual(dolp_val.shape, (3,))
        self.assertEqual(docp_val.shape, (3,))
        self.assertEqual(aop_val.shape, (3,))
        self.assertEqual(dop_val.shape, (3,))


class TestAsFunctions(unittest.TestCase):
    """测试类型转换函数 as_jones 和 as_stokes"""

    def test_as_jones_with_jones(self):
        """as_jones 输入琼斯矢量应直接返回"""
        ex = np.array([1.0])
        ey = np.array([0.0])
        ex_out, ey_out = as_jones(ex, ey)

        assert_array_almost_equal(ex_out, ex)
        assert_array_almost_equal(ey_out, ey)

    def test_as_jones_with_stokes(self):
        """as_jones 输入斯托克斯矢量应转换"""
        s0 = np.array([1.0])
        s1 = np.array([1.0])
        s2 = np.array([0.0])
        s3 = np.array([0.0])

        ex, ey = as_jones(s0, s1, s2, s3)

        # 应该得到水平偏振
        assert_array_almost_equal(ex, 1.0)
        assert_array_almost_equal(ey, 0.0)

    def test_as_stokes_with_stokes(self):
        """as_stokes 输入斯托克斯矢量应直接返回"""
        s0 = np.array([1.0])
        s1 = np.array([1.0])
        s2 = np.array([0.0])
        s3 = np.array([0.0])

        s0_out, s1_out, s2_out, s3_out = as_stokes(s0, s1, s2, s3)

        assert_array_almost_equal(s0_out, s0)
        assert_array_almost_equal(s1_out, s1)
        assert_array_almost_equal(s2_out, s2)
        assert_array_almost_equal(s3_out, s3)

    def test_as_stokes_with_jones(self):
        """as_stokes 输入琼斯矢量应转换"""
        ex = np.array([1.0])
        ey = np.array([0.0])

        s0, s1, s2, s3 = as_stokes(ex, ey)

        # 应该得到水平偏振的 Stokes 参数
        assert_array_almost_equal(s0, 1.0)
        assert_array_almost_equal(s1, 1.0)
        assert_array_almost_equal(s2, 0.0)
        assert_array_almost_equal(s3, 0.0)

    def test_as_functions_with_invalid_dim(self):
        """测试 as_jones 和 as_stokes 对无效维度的处理"""
        # 传入3个向量（既不是2也不是4）
        with self.assertRaises(AssertionError):
            as_jones(np.array([1]), np.array([2]), np.array([3]))

        with self.assertRaises(AssertionError):
            as_stokes(np.array([1]), np.array([2]), np.array([3]))


class TestPassJones(unittest.TestCase):
    """测试琼斯矩阵对琼斯矢量的作用"""

    def test_identity_matrix(self):
        """测试单位矩阵"""
        ex = np.array([1.0])
        ey = np.array([0.5])
        mat = np.eye(2)

        ex_out, ey_out = pass_jones(ex, ey, mat=mat)

        assert_array_almost_equal(ex_out, ex)
        assert_array_almost_equal(ey_out, ey)

    def test_half_wave_plate(self):
        """测试半波片：旋转偏振方向"""
        # 半波片矩阵（快轴水平）
        hwp = np.array([[1, 0], [0, -1]])

        # 45° 线偏振输入
        ex = np.array([1.0 / np.sqrt(2)])
        ey = np.array([1.0 / np.sqrt(2)])

        ex_out, ey_out = pass_jones(ex, ey, mat=hwp)

        # 输出应该是 -45° 线偏振
        assert_array_almost_equal(ex_out, 1.0 / np.sqrt(2))
        assert_array_almost_equal(ey_out, -1.0 / np.sqrt(2))

        # 验证偏振角变化
        aop_in = aop(ex, ey)
        aop_out = aop(ex_out, ey_out)
        # 半波片将偏振角旋转 90°（即 -π/2）
        assert_array_almost_equal(aop_out - aop_in, -np.pi / 2)

    def test_quarter_wave_plate(self):
        """测试四分之一波片：线偏振转圆偏振"""
        # 四分之一波片矩阵（快轴水平）
        qwp = np.array([[1, 0], [0, 1j]])

        # 45° 线偏振输入
        ex = np.array([1.0 / np.sqrt(2)])
        ey = np.array([1.0 / np.sqrt(2)])

        ex_out, ey_out = pass_jones(ex, ey, mat=qwp)

        # 输出应该是圆偏振
        # 验证圆偏振度 = 1
        docp_val = docp(ex_out, ey_out)
        assert_array_almost_equal(docp_val, 1.0)

    def test_array_input(self):
        """测试数组输入"""
        ex = np.array([1.0, 0.0])
        ey = np.array([0.0, 1.0])
        mat = np.eye(2)

        ex_out, ey_out = pass_jones(ex, ey, mat=mat)

        self.assertEqual(ex_out.shape, (2,))
        self.assertEqual(ey_out.shape, (2,))
        assert_array_almost_equal(ex_out, ex)
        assert_array_almost_equal(ey_out, ey)

    def test_invalid_matrix(self):
        """测试无效的琼斯矩阵"""
        ex = np.array([1.0])
        ey = np.array([0.0])

        # 非 2x2 矩阵应该抛出异常
        invalid_mat = np.array([1, 2, 3])
        with self.assertRaises(AssertionError):
            pass_jones(ex, ey, mat=invalid_mat)

        # 3x3 矩阵也应该抛出异常
        invalid_mat = np.eye(3)
        with self.assertRaises(AssertionError):
            pass_jones(ex, ey, mat=invalid_mat)


class TestNumericalStability(unittest.TestCase):
    """测试数值稳定性"""

    def test_zero_intensity(self):
        """测试零强度情况"""
        ex = np.array([0.0])
        ey = np.array([0.0])

        # 这些函数应该能处理零强度而不抛出异常
        s0, s1, s2, s3 = jones2stokes(ex, ey)
        assert_array_almost_equal(s0, 0.0)

        # 偏振参数应该返回 0
        dolp_val = dolp(ex, ey)
        assert_array_almost_equal(dolp_val, 0.0)

        docp_val = docp(ex, ey)
        assert_array_almost_equal(docp_val, 0.0)

        dop_val = dop(ex, ey)
        assert_array_almost_equal(dop_val, 0.0)

        # aop 应该返回 0（无定义时设为 0）
        aop_val = aop(ex, ey)
        assert_array_almost_equal(aop_val, 0.0)

    def test_large_values(self):
        """测试大数值（避免溢出）"""
        ex = np.array([1e6])
        ey = np.array([1e6])

        # 归一化后的 Stokes 参数应该在合理范围内
        s0, s1, s2, s3 = jones2stokes(ex, ey)

        # S0 应该很大
        self.assertGreater(s0, 1e12)

        # 偏振参数应该仍然在 [0, 1] 范围内
        dop_val = dop(ex, ey)
        self.assertLessEqual(dop_val, 1.0)
        self.assertGreaterEqual(dop_val, 0.0)

    def test_extreme_values(self):
        """测试极端值"""
        # 非常小的值
        ex = np.array([1e-12])
        ey = np.array([1e-12])

        # 不应该抛出异常
        s0, s1, s2, s3 = jones2stokes(ex, ey)
        dolp_val = dolp(ex, ey)
        dop_val = dop(ex, ey)

        # 应该返回合理的值
        self.assertFalse(np.isnan(dolp_val))
        self.assertFalse(np.isnan(dop_val))


if __name__ == '__main__':
    unittest.main()