"""壁面律：Spalding（1961）全 y+ 范围的单一关系式（粘性底层、缓冲层、对数层连续）。

    y+ = u+ + e^(-kappa B) [ e^(kappa u+) - 1 - kappa u+ - (kappa u+)^2/2 - (kappa u+)^3/6 ]

给定匹配点切向速度 U、壁距 y、运动粘度 nu，Re_y = U y / nu = u+ y+(u+)。f(u+) = u+ y+(u+) - Re_y 在 u+ > 0 上
严格单调递增（y+ 与 dy+/du+ 均为正），对 u+ 做带区间保护的 Newton：每步保持根所在区间 [lo, hi]，Newton 步落到
区间外时取中点，二次收敛且不会发散。u_tau = U / u+，tau_w = rho u_tau^2。

## 极小 Re_y（切向速度只剩舍入）

法向与来流平行的壁面（钝体迎风面、背风面）在均匀初场上切向速度是舍入量级，Re_y 可以小到 1e-29。这些点是合法
输入（粘性底层 u+ = sqrt(Re_y)，tau_w = mu U / y），必须解到与其余点同样的相对精度：

* y+ 里的尾项 `e^x - 1 - x - x^2/2 - x^3/6` 在小 x 上直接相减全是舍入（x < 1e-16 时 `e^x` 就是 1，尾项退化成
  `-x`，y+ 系统性小 5%），小 x 上用 Taylor 展开（`_SERIES_BELOW`）；
* 收敛判据是相对的（绝对容差对 u+ = 1e-15 没有约束力）；
* 步长已被舍入掉（`u_new == u`）即已收敛，不能按"落在区间外"跳到中点。

修复前 cube_demo 体网格（79 万单元）第一步就报未收敛：22830 个壁面点里 195 个 Re_y < 1e-10，其中 97 个
（Re_y 1e-29 ~ 1e-26）相对误差 4e-6 ~ 2e-3。

数组模块无关（`xp` 为 numpy 或 cupy）。
"""

KAPPA = 0.41
B_LOG = 5.2

#: u+ 的区间上限：u+ y+(u+) 在 u+ = 200 处约 1e37，远超任何物理 Re_y（Re_y = 1e12 时 u+ 约 72），
#: 夹住它只是让 exp(kappa u+) 在迭代早期不溢出
U_PLUS_CAP = 200.0

#: `x = kappa u+` 小于它时 y+ 的尾项用 Taylor 展开：此处截断误差相对尾项约 6e-12、尾项相对 y+ 约 2e-9，合起来
#: 远低于机器精度；直接相减的舍入相对 y+ 在这里约 1e-15，往上更小。
_SERIES_BELOW = 0.01


def spalding_y_plus(xp, u_plus, kappa: float = KAPPA, B: float = B_LOG):
    """y+(u+) 与 dy+/du+。"""
    ku = kappa * u_plus
    c = xp.exp(-kappa * B)
    e = xp.exp(ku)
    tail = xp.where(ku < _SERIES_BELOW,
                    ku * ku * ku * ku / 24.0 * (1.0 + ku / 5.0 * (1.0 + ku / 6.0 * (1.0 + ku / 7.0))),
                    e - 1.0 - ku - 0.5 * ku * ku - ku * ku * ku / 6.0)
    y_plus = u_plus + c * tail
    dy = 1.0 + c * kappa * (e - 1.0 - ku - 0.5 * ku * ku)       # 舍入相对 1 可忽略，不需要展开
    return y_plus, dy


def solve_u_plus(xp, re_y, kappa: float = KAPPA, B: float = B_LOG, tol: float = 1e-13, max_iter: int = 60):
    """解 u+ y+(u+) = Re_y（Re_y >= 0）。返回 (u+, 未收敛点数)。Re_y = 0 处 u+ = 0。

    对 g(u+) = ln(u+ y+(u+) / Re_y) 做 Newton（对数层里 u+ y+ 随 u+ 指数增长，取对数后近似线性，
    远离根时也是大步收敛），每步保持根所在区间、步子落到区间外时取中点。比值在根附近接近 1，取对数没有相消；
    两个对数相减在 |ln Re_y| 大时丢精度（Re_y = 1e-15 处相对误差 1e-14）。
    """
    re_y = xp.maximum(xp.asarray(re_y, dtype=xp.float64), 0.0)
    active = re_y > 0.0
    re_safe = xp.where(active, re_y, 1.0)
    # 区间：y+ >= u+ 给出 u+^2 <= u+ y+ = Re_y，故根在 (0, min(sqrt(Re_y), U_PLUS_CAP)]
    hi = xp.minimum(xp.sqrt(re_y), U_PLUS_CAP)
    lo = xp.zeros_like(re_y)
    # 初值：粘性底层（Re_y < 100）取 sqrt(Re_y)，否则取对数律估计 ln(Re_y)/kappa（都夹在区间内）
    u = xp.where(re_y < 100.0, hi, xp.minimum(hi, xp.log(xp.maximum(re_y, 1.0)) / kappa))
    u = xp.where(active, u, 1.0)
    for _ in range(max_iter):
        y_plus, dy = spalding_y_plus(xp, u, kappa, B)
        g = xp.log(u * y_plus / re_safe)
        lo = xp.where(g < 0.0, u, lo)
        hi = xp.where(g > 0.0, u, hi)
        u_new = u - g / (1.0 / u + dy / y_plus)
        outside = ((u_new <= lo) | (u_new >= hi)) & (u_new != u)    # 步长被舍入掉是已收敛（模块文档）
        u_new = xp.where(outside, 0.5 * (lo + hi), u_new)
        done = (xp.abs(u_new - u) <= tol * u_new) | ~active
        u = xp.where(active, u_new, 1.0)
        if bool(xp.all(done)):
            break
    u = xp.where(active, u, 0.0)
    y_plus, _ = spalding_y_plus(xp, u, kappa, B)
    residual = xp.abs(u * y_plus - re_y)
    n_bad = int(xp.count_nonzero(active & (residual > 1e-10 * xp.maximum(re_y, 1e-300))))
    return u, n_bad


def wall_shear_stress(xp, u_tangent, y, rho, nu, kappa: float = KAPPA, B: float = B_LOG):
    """匹配点切向速度矢量 `u_tangent (..., 3)`、壁距 y、密度 rho、运动粘度 nu -> (tau_w (..., 3), y+ (...))。

    tau_w 是壁面对流体的剪应力矢量（与切向速度反向），量值 rho u_tau^2。
    """
    U = xp.sqrt(xp.sum(u_tangent * u_tangent, axis=-1))
    u_plus, n_bad = solve_u_plus(xp, U * y / nu, kappa, B)
    if n_bad:
        raise RuntimeError(f"壁面律 Newton 在 {n_bad} 个点上未收敛")
    moving = u_plus > 0.0
    u_tau = xp.where(moving, U / xp.where(moving, u_plus, 1.0), 0.0)
    unit = xp.where(moving[..., None], u_tangent / xp.where(moving, U, 1.0)[..., None], 0.0)
    tau = -(rho * u_tau * u_tau)[..., None] * unit
    return tau, u_tau * y / nu


def wall_shear_stress_linearization(xp, u_tangent, y, rho, mu, kappa: float = KAPPA, B: float = B_LOG):
    """`wall_shear_stress` 的解析线性化（分子动力粘度 mu 固定，nu = mu/rho）。

    tau = -a(U, rho) u_t，a = rho U / u+^2，U = |u_t|，u+ 由 u+ y+(u+) = Re_y = U y rho / mu 给出，
    du+/dRe_y = 1 / (y+ + u+ dy+/du+)。于是

        dtau/du_t = -(a I + (da/dU) u_t u_t^T / U)
        dtau/drho = -(da/drho) u_t

    U = 0 处取极限（粘性底层 u+^2 -> Re_y）：a = mu / y，其余两项为零。

    Returns:
        (tau (..., 3), dtau/du_t (..., 3, 3)，dtau/drho (..., 3))；u_t 作为独立矢量求导（不含切向投影）
    """
    U = xp.sqrt(xp.sum(u_tangent * u_tangent, axis=-1))
    re_y = U * y * rho / mu
    u_plus, n_bad = solve_u_plus(xp, re_y, kappa, B)
    if n_bad:
        raise RuntimeError(f"壁面律 Newton 在 {n_bad} 个点上未收敛")
    moving = u_plus > 0.0
    up = xp.where(moving, u_plus, 1.0)
    Us = xp.where(moving, U, 1.0)
    y_plus, dy = spalding_y_plus(xp, up, kappa, B)
    dup_dre = 1.0 / (y_plus + up * dy)
    a = xp.where(moving, rho * U / (up * up), mu / y)
    tail = 2.0 * rho * U / up ** 3 * dup_dre                     # 2 rho U / u+^3 * du+/dRe_y
    da_dU = xp.where(moving, rho / (up * up) - tail * y * rho / mu, 0.0)
    da_drho = xp.where(moving, U / (up * up) - tail * U * y / mu, 0.0)
    eye = xp.eye(3)
    dtau_du = -(a[..., None, None] * eye
                + (da_dU / Us)[..., None, None] * u_tangent[..., :, None] * u_tangent[..., None, :])
    tau = -a[..., None] * u_tangent
    return tau, dtau_du, -da_drho[..., None] * u_tangent
