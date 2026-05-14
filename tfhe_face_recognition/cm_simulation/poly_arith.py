"""
Z_q[X]/(X^N+1) 多项式算术
用于 CM-GGSW 的仿真层（Python 级别的正确性验证）。

对于实际性能，使用 BioVite 的 Rust 实现（via Python bindings）。
"""

import numpy as np
from typing import Union

IntArray = np.ndarray   # dtype=np.int64 或 object（任意精度）


# ─── negacyclic 多项式乘法 ────────────────────────────────────────────────────

def negacyclic_polymul(a: IntArray, b: IntArray, q: int = None) -> IntArray:
    """
    在 Z_q[X]/(X^N+1) 中做多项式乘法。

    a, b: 长度 N 的系数数组（整数）
    q:    模数（若为 None 则不取模，保留精确整数）
    返回: 长度 N 的结果数组

    原理：negacyclic 卷积：
      (a·b)[k] = Σ_{i+j=k} a_i·b_j  -  Σ_{i+j=k+N} a_i·b_j
    """
    N = len(a)
    assert len(b) == N, "多项式长度不一致"

    # 使用 numpy convolve（O(N²)，对 N=512 足够快）
    full = np.convolve(a.astype(np.int64), b.astype(np.int64))
    result = np.zeros(N, dtype=np.int64)
    for i in range(len(full)):
        if i < N:
            result[i] += full[i]
        else:
            result[i - N] -= full[i]

    if q is not None:
        result = result % q
    return result


def negacyclic_polymul_fft(a: IntArray, b: IntArray, q: int = None) -> IntArray:
    """
    FFT 加速版 negacyclic 多项式乘法（速度更快，适合 N=512 的仿真）。

    使用"twist + FFT + pointwise + IFFT + untwist"技巧将
    Z[X]/(X^N+1) 的 negacyclic 卷积转化为 N 点 DFT 乘法。
    注：对 q=2^64 量级有浮点精度损失，仅用于仿真验证。
    """
    N = len(a)
    assert len(b) == N

    k = np.arange(N)
    # primitive 2N-th root of unity: ψ = e^{iπ/N}
    psi = np.exp(1j * np.pi / N)
    twist = psi ** k          # [ψ^0, ψ^1, ..., ψ^{N-1}]

    A = np.fft.fft(a.astype(complex) * twist)
    B = np.fft.fft(b.astype(complex) * twist)
    C = np.fft.ifft(A * B)
    result = np.round((C * (psi ** (-k))).real).astype(np.int64)

    if q is not None:
        result = result % q
    return result


def poly_add(a: IntArray, b: IntArray, q: int = None) -> IntArray:
    """多项式加法（系数逐项相加，可选取模）。"""
    result = a.astype(np.int64) + b.astype(np.int64)
    if q is not None:
        result = result % q
    return result


def poly_sub(a: IntArray, b: IntArray, q: int = None) -> IntArray:
    """多项式减法。"""
    result = a.astype(np.int64) - b.astype(np.int64)
    if q is not None:
        result = result % q
    return result


def poly_scalar_mul(a: IntArray, scalar: int, q: int = None) -> IntArray:
    """多项式与标量相乘。"""
    result = a.astype(np.int64) * scalar
    if q is not None:
        result = result % q
    return result


# ─── negacyclic 内积 ──────────────────────────────────────────────────────────

def negacyclic_inner_product_constant_term(template: IntArray,
                                            query_twisted: IntArray,
                                            q: int = None) -> int:
    """
    计算 template(X) · query_twisted(X) mod (X^N+1) 的常数项。

    BioVite 内积技巧：
      - template = [x_0, x_1, ..., x_{N-1}]（量化特征）
      - query_twisted = [q_0, -q_{N-1}, -q_{N-2}, ..., -q_1]（negacyclic twist）
      - 乘积的常数项 = Σ x_i · q_i = ⟨template, query⟩

    这是 BioVite GGSW ⊡ GLWE 外积解密后常数项的明文等价。
    """
    product = negacyclic_polymul_fft(template, query_twisted, q)
    return int(product[0])


def make_negacyclic_twist(query: np.ndarray) -> np.ndarray:
    """
    对查询特征向量做 negacyclic twist 变换（与 BioVite 一致）：
      twist[0]  = q[0]
      twist[i]  = -q[N-i]  for i = 1, ..., N-1
    """
    N = len(query)
    twisted = np.zeros(N)
    twisted[0] = query[0]
    for i in range(1, N):
        twisted[i] = -query[N - i]
    return twisted


# ─── 小整数模运算工具 ─────────────────────────────────────────────────────────

def centered_mod(x: int, q: int) -> int:
    """
    将 x 映射到 [-q/2, q/2) 的中心表示。
    用于解密时的 rounding。
    """
    x_mod = int(x) % q
    if x_mod > q // 2:
        x_mod -= q
    return x_mod


def gadget_decompose(poly: IntArray, base_log: int, level: int,
                     q: int) -> list:
    """
    对多项式做 gadget 分解（用于 GGSW 外积计算的仿真）。

    返回 level 个多项式 [β_1, β_2, ..., β_L]，每个系数在 [-B/2, B/2) 内，
    满足：poly ≈ Σ_{j=1}^{level} β_j × (q / B^j)

    **重要**：j 从 1 → level 升序（最高有效位优先），
    因此 result[j-1] 对应 scale = q / B^j。
    这与 GGSW 构造中 levels[lev] 对应 scale = q / B^{lev+1} 保持一致。

    B = 2^{base_log}。
    """
    B = 1 << base_log
    result = []
    remainder = poly.astype(np.int64).copy()
    # j 从 1 到 level 升序（most-significant first）
    for j in range(1, level + 1):
        scale = q >> (base_log * j)       # q / B^j
        if scale == 0:
            result.append(np.zeros(len(poly), dtype=np.int64))
            continue
        beta = np.round(remainder.astype(float) / scale).astype(np.int64)
        beta = np.array([centered_mod(int(v), B) for v in beta], dtype=np.int64)
        result.append(beta)
        remainder = remainder - beta * scale
    return result


# ─── 验证工具 ─────────────────────────────────────────────────────────────────

def verify_inner_product(x: np.ndarray, q: np.ndarray,
                         he_scale: float = 500.0,
                         delta: int = 1 << 21,
                         plaintext_modulus: int = 1 << 19) -> dict:
    """
    验证 negacyclic 内积技巧的正确性。
    模拟 BioVite GGSW ⊡ GLWE 明文层面的计算。
    """
    N = len(x)
    # 量化
    x_int = np.round(x * he_scale).astype(np.int64)
    q_int = np.round(q * he_scale).astype(np.int64)
    # twist
    q_twisted = make_negacyclic_twist(q_int)
    # 内积（明文）
    inner_plain = float(np.dot(x, q))
    # 内积（量化，negacyclic 多项式乘积常数项）
    prod = negacyclic_polymul_fft(x_int, q_twisted.astype(np.int64))
    inner_he = prod[0] / (he_scale ** 2)
    return {
        "plaintext_inner_product": inner_plain,
        "he_inner_product": inner_he,
        "error": abs(inner_plain - inner_he),
    }
