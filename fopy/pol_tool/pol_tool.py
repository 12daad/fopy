from typing import Final

import numpy as np

from numpy.typing import NDArray

JONES_VEC_DIM: Final = 2
STOKES_VEC_DIM: Final = 4
type Mat = NDArray
type JonesVec = tuple[Mat, Mat]
type StokesVec = tuple[Mat, Mat, Mat, Mat]


def _vec_dim_check(*vec: Mat, specified_dim: int = None) -> None:
    if specified_dim is None:
        assert len(vec) == JONES_VEC_DIM or len(vec) == STOKES_VEC_DIM, \
            f"Input vector must be {JONES_VEC_DIM}(Jones Vector) " \
            f"or {STOKES_VEC_DIM}(Stokes Vector) dimensional, but {len(vec)}"
    else:
        assert len(vec) == specified_dim, \
            f"Input vector must be {specified_dim} dimensional, but {len(vec)}"


def as_jones(*vec: Mat) -> JonesVec:
    _vec_dim_check(*vec)
    dim = len(vec)
    if dim == JONES_VEC_DIM:
        return vec[0], vec[1]
    else:
        return stokes2jones(*vec)


def as_stokes(*vec: Mat) -> StokesVec:
    _vec_dim_check(*vec)
    dim = len(vec)
    if dim == STOKES_VEC_DIM:
        return vec[0], vec[1], vec[2], vec[3]
    else:
        return jones2stokes(*vec)


def jones2stokes(*vec: Mat) -> StokesVec:
    _vec_dim_check(*vec, specified_dim=JONES_VEC_DIM)
    ex, ey = vec
    s0 = np.abs(ex)**2 + np.abs(ey)**2
    s1 = np.abs(ex)**2 - np.abs(ey)**2
    s2 = 2 * np.real(ex * np.conj(ey))
    s3 = -2 * np.imag(ex * np.conj(ey))
    return s0, s1, s2, s3


def stokes2jones(*vec: Mat) -> JonesVec:
    _vec_dim_check(*vec, specified_dim=STOKES_VEC_DIM)
    s0, s1, s2, s3 = vec

    # 避免除零：当 s0 + s1 = 0 时，ex = 0，此时 ey 需要特殊处理
    # 但物理上 s0 + s1 >= 0，且当完全线偏振且 s0 = s1 时，ex = 0
    # 此时使用极限情况处理
    ex_sq = (s0 + s1) / 2
    ex = np.sqrt(ex_sq)

    # 处理 ex = 0 的情况（完全垂直偏振）
    # 当 ex ≈ 0 时，使用公式 ey = (s2 + 1j*s3) / (2*ex) 会除零
    # 实际上此时 |ey|^2 = (s0 - s1)/2
    with np.errstate(divide='ignore', invalid='ignore'):
        ey = (s2 + 1j * s3) / (2 * ex)
        # 处理除零或无效值：当 ex 接近 0 时
        mask = np.abs(ex) < 1e-12
        if np.any(mask):
            # 当 ex = 0 时，ey 的幅度由 s0 - s1 决定，相位任意（取 0）
            ey_mag = np.sqrt((s0 - s1) / 2)
            ey = np.where(mask, ey_mag, ey)

    return ex, ey


def dolp(*vec: Mat) -> NDArray:
    """
    Degree of Linear Polarization (DoLP)
    线偏振度：描述光波中线偏振成分的比例
    DoLP = sqrt(S1^2 + S2^2) / S0
    """
    s0, s1, s2, s3 = as_stokes(*vec)

    # 避免除零
    with np.errstate(divide='ignore', invalid='ignore'):
        dolp_val = np.sqrt(s1**2 + s2**2) / s0
        # 当 s0 = 0 时，DoLP 无定义，设为 0
        dolp_val = np.where(s0 == 0, 0, dolp_val)
        # 数值裁剪到 [0, 1] 范围（避免浮点误差）
        dolp_val = np.clip(dolp_val, 0, 1)

    return dolp_val


def docp(*vec: Mat) -> NDArray:
    """
    Degree of Circular Polarization (DoCP)
    圆偏振度：描述光波中圆偏振成分的比例
    DoCP = |S3| / S0
    """
    s0, s1, s2, s3 = as_stokes(*vec)

    with np.errstate(divide='ignore', invalid='ignore'):
        docp_val = np.abs(s3) / s0
        docp_val = np.where(s0 == 0, 0, docp_val)
        docp_val = np.clip(docp_val, 0, 1)

    return docp_val


def aop(*vec: Mat) -> NDArray:
    """
    Angle of Polarization (AoP)
    偏振角：线偏振光的振动方向角
    AoP = 0.5 * arctan2(S2, S1)  [弧度]
    返回范围：[-π/2, π/2]
    """
    s0, s1, s2, s3 = as_stokes(*vec)

    # 当 S1 = S2 = 0 时，偏振角无定义，设为 0
    aop_val = 0.5 * np.arctan2(s2, s1)

    return aop_val


def dop(*vec: Mat) -> NDArray:
    """
    Degree of Polarization (DoP)
    偏振度：描述光波总偏振程度（线偏振 + 圆偏振）
    DoP = sqrt(S1^2 + S2^2 + S3^2) / S0
    DoP = 1 表示完全偏振，DoP = 0 表示完全非偏振
    """
    s0, s1, s2, s3 = as_stokes(*vec)

    with np.errstate(divide='ignore', invalid='ignore'):
        dop_val = np.sqrt(s1**2 + s2**2 + s3**2) / s0
        dop_val = np.where(s0 == 0, 0, dop_val)
        dop_val = np.clip(dop_val, 0, 1)

    return dop_val


def pass_jones(*vec: Mat, mat: NDArray) -> JonesVec:
    """
    琼斯矢量通过光学系统（琼斯矩阵）
    输出 E_out = mat @ E_in

    Args:
        *vec: 输入琼斯矢量 (Ex, Ey)
        mat: 2x2 琼斯矩阵

    Returns:
        输出琼斯矢量 (Ex', Ey')
    """
    _vec_dim_check(*vec, specified_dim=JONES_VEC_DIM)

    # 将琼斯矢量转为列向量
    ex, ey = vec

    # 确保 mat 是 2x2 矩阵
    assert mat.shape == (2, 2), f"Jones matrix must be 2x2, got {mat.shape}"

    # 矩阵乘法：E_out = M @ E_in
    # 输入向量形状 (2, N) 或 (2,)
    # 需要处理输入是一维还是二维的情况
    if ex.ndim == 0 or ex.ndim == 1:
        # 标量或一维情况
        ein = np.stack([ex, ey], axis=0)
        eout = mat @ ein
    else:
        # 二维情况：假设第一维是偏振分量 (2, N)
        # 需要将输入 reshape 为 (2, N)
        ein = np.stack([ex, ey], axis=0)
        eout = mat @ ein

    # 拆分输出
    return eout[0], eout[1]
