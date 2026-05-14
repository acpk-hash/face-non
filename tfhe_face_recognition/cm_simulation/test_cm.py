"""
CM-GGSW 功能测试：验证 w 个模板的批量内积正确性。
使用 Python CmCryptoEngine 仿真层（不依赖 Rust biovite_cm 绑定）。
用法：python -m cm_simulation.test_cm
"""
import random
import math
import numpy as np

from .params import CmTfheParams
from .cm_core import CmCryptoEngine, CmSecretKey
from .poly_arith import make_negacyclic_twist, centered_mod

def rand_vec(n):
    v = [random.gauss(0, 1) for _ in range(n)]
    norm = math.sqrt(sum(x*x for x in v))
    return [x / norm for x in v]

N = 16         # 小维度便于快速测试（仿真层）
W = 4          # 一次打包的模板数
SCALE = 10     # 量化缩放因子

print(f"N={N}, W={W}, SCALE={SCALE}")

# ── 生成随机归一化模板和查询 ──────────────────────────────
templates = [rand_vec(N) for _ in range(W)]
query     = rand_vec(N)

# 明文 negacyclic 内积（常数项 = 标准内积经 negacyclic twist）
def negacyclic_ip(t, q):
    ip = t[0]*q[0]
    for i in range(1, N):
        ip -= t[i] * q[N-i]
    return ip

expected = [negacyclic_ip(t, query) for t in templates]
print("Expected negacyclic IPs:", [f"{v:.4f}" for v in expected])

# ── 设置仿真参数和引擎 ────────────────────────────────────
params = CmTfheParams(
    polynomial_size=N,
    glwe_dimension=1,
    packing_width=W,
    feature_dim=N,
    he_scale=float(SCALE),
    decomp_level=3,
    decomp_base_log=10,
    plaintext_modulus=1 << 10,
)

engine = CmCryptoEngine(params, rng_seed=42)
sk = CmSecretKey.generate(params, rng=np.random.default_rng(43))

# ── 量化模板和查询 ────────────────────────────────────────
template_polys = [
    np.round(np.array(t) * SCALE).astype(np.int64) for t in templates
]
query_twisted = np.round(
    make_negacyclic_twist(np.array(query) * SCALE)
).astype(np.int64)

# ── CM-GGSW 加密 + 批量内积 + 解密 ──────────────────────
cm_ggsw = engine.cm_ggsw_encrypt(template_polys, sk)
he_sims = engine.batch_inner_products(cm_ggsw, query_twisted, sk)

print(f"\nCM-GGSW poly count: {cm_ggsw.size_bytes() // 8} int64 values")

# ── 解密并比较 ────────────────────────────────────────────
print("\nSlot | Expected | Decrypted | Error")
print("-----|----------|-----------|------")
for j in range(W):
    err = abs(he_sims[j] - expected[j])
    print(f"  {j}  |  {expected[j]:+.4f}  |  {he_sims[j]:+.4f}   | {err:.4f}")

max_err = max(abs(he_sims[j] - expected[j]) for j in range(W))
status = "PASS" if max_err < 0.1 else "FAIL"
print(f"\nMax error: {max_err:.4f}  [{status}]")
