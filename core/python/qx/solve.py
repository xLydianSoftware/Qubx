"""A small convex solver for rebalancing: what to hold next, when trading costs money and a few limits couple the rows.

    maximize    sum_j  value_j w_j - cost_j |w_j - held_j| - impact_j |w_j - held_j|^1.5  -  sum_r price_r short_r
    subject to  lower_j <= w_j <= upper_j
                rows_r . w + short_r >= floor_r,   short_r >= 0   (a row with an infinite price is hard)

The primal-dual interior-point method with Mehrotra's predictor and corrector. Each w is the held weight plus a buy less
a sell, so the objective is separable, and the Newton system reduces to one small matrix, limits x limits. The time is
linear in the number of weights.
"""

import numpy as np
from numba import njit

FIXED = 1e-12  # a range narrower than this has no variable
OPTIMAL, OUT_OF_ITERATIONS, STALLED = 0, 1, 2


@njit(cache=True)
def rebalance(value, cost, impact, held, lower, upper, rows, floor, price, tol=1e-13, max_iter=80):
    """(weights, each row's shadow price, status). `tol` bounds the mean complementarity, in units of the objective."""
    for one in (value, cost, impact, lower, upper):
        if len(one) != len(held):
            raise ValueError("value, cost, impact, held, lower and upper need one value per weight")
    if rows.shape != (len(floor), len(held)) or len(price) != len(floor):
        raise ValueError("rows need a floor and a price each, and one value per weight")
    of, sign, z, low, high = _legs(held, lower, upper)
    n, m = len(of), len(floor)
    base = np.minimum(np.maximum(held, lower), upper)
    w = base.copy()
    if n == 0:
        return w, np.zeros(m), OPTIMAL
    c = np.empty(n)
    k = np.empty(n)
    g = np.empty((m, n))
    b = floor.copy()
    for i in range(n):
        j = of[i]
        c[i], k[i] = cost[j] - sign[i] * value[j], impact[j]
        for r in range(m):
            g[r, i] = sign[i] * rows[r, j]
    for r in range(m):
        for j in range(len(held)):
            b[r] -= rows[r, j] * (held[j] if upper[j] - lower[j] > FIXED else base[j])

    soft = np.isfinite(price)
    mu = 0.1
    a, d = z - low, high - z  # room to each bound, with duals la and ld
    la, ld = mu / a, mu / d
    s = np.maximum(_dot(g, z) - b, 1e-2)  # each row's slack, with dual y
    y = mu / s
    v, u = np.zeros(m), np.ones(m)  # a soft row's shortfall, with dual u; y + u = price
    for r in range(m):
        if soft[r]:
            y[r] = min(y[r], 0.5 * price[r])
            u[r] = price[r] - y[r]
            v[r] = mu / u[r]
    pairs = 2 * n + m + soft.sum()
    scale_c, scale_b = 1.0 + np.abs(c).max(), 1.0 + (np.abs(b).max() if m else 0.0)

    status = OUT_OF_ITERATIONS
    for _ in range(max_iter):
        root = np.sqrt(z)
        dual = c + 1.5 * k * root - la + ld
        for r in range(m):
            dual -= y[r] * g[r]
        primal = _dot(g, z) + v - s - b
        split = np.where(soft, price - y - u, 0.0)
        mu = ((a * la).sum() + (d * ld).sum() + (s * y).sum() + (v * u).sum()) / pairs
        if mu <= tol and np.abs(dual).max() <= 1e-9 * scale_c and _largest(primal) <= 1e-10 * scale_b:
            status = OPTIMAL
            break

        theta = 0.75 * k / root + la / a + ld / d
        weight = s / y + v / u
        factor = _factor(g, theta, weight)
        da, dd, ds, dv = np.zeros(n), np.zeros(n), np.zeros(m), np.zeros(m)
        dla, dld, dy, du = np.zeros(n), np.zeros(n), np.zeros(m), np.zeros(m)
        aim = 0.0
        for _corrector in range(2):
            ra, rd = aim - a * la - da * dla, aim - d * ld - dd * dld
            rs, rv = aim - s * y - ds * dy, np.where(soft, aim - v * u - dv * du, 0.0)
            rhs = (ra / a - rd / d - dual) / theta
            dy = _solve(factor, rs / y - (rv - v * split) / u - primal - _dot(g, rhs))
            dz = rhs.copy()
            for r in range(m):
                dz += dy[r] * g[r] / theta
            da, dd = dz, -dz
            dla, dld = (ra - la * dz) / a, (rd + ld * dz) / d
            ds = (rs - s * dy) / y
            du = np.where(soft, split - dy, 0.0)
            dv = (rv - v * du) / u
            step = min(_reach(a, da), _reach(d, dd), _reach(la, dla), _reach(ld, dld))
            step = min(step, _reach(s, ds), _reach(y, dy), _reach(v, dv), _reach(u, du))
            if aim == 0.0:
                after = ((a + step * da) * (la + step * dla)).sum() + ((d + step * dd) * (ld + step * dld)).sum()
                after += ((s + step * ds) * (y + step * dy)).sum() + ((v + step * dv) * (u + step * du)).sum()
                aim = mu * min(after / pairs / mu, 1.0) ** 3
        step = min(1.0, 0.995 * step)
        if not step > 1e-10:
            status = STALLED
            break
        z, a, d = z + step * dz, a + step * da, d + step * dd
        la, ld = la + step * dla, ld + step * dld
        s, y, v, u = s + step * ds, y + step * dy, v + step * dv, u + step * du

    for i in range(n):
        if i == 0 or of[i] != of[i - 1]:
            w[of[i]] = held[of[i]]
        w[of[i]] += sign[i] * z[i]
    return w, y, status


@njit(cache=True)
def _legs(held, lower, upper):
    """The variables: a buy (+1) and a sell (-1) of each weight that can move, as (row, sign, start, low, high)."""
    of, sign = np.empty(2 * len(held), np.int64), np.empty(2 * len(held))
    low, high = np.empty(2 * len(held)), np.empty(2 * len(held))
    n = 0
    for j in range(len(held)):
        if upper[j] - lower[j] <= FIXED:
            continue
        for side in (1.0, -1.0):
            near, far = (lower[j], upper[j]) if side > 0.0 else (upper[j], lower[j])
            most, least = side * (far - held[j]), max(side * (near - held[j]), 0.0)
            if most - least > FIXED:
                of[n], sign[n], low[n], high[n] = j, side, least, most
                n += 1
    low, high = low[:n], high[:n]
    start = low + np.minimum(0.5 * (high - low), 1e-2)
    return of[:n], sign[:n], start, low, high


@njit(cache=True)
def _dot(g, x):
    out = np.zeros(g.shape[0])
    for r in range(g.shape[0]):
        for i in range(g.shape[1]):
            out[r] += g[r, i] * x[i]
    return out


@njit(cache=True)
def _largest(x):
    return np.abs(x).max() if len(x) else 0.0


@njit(cache=True)
def _reach(x, dx):
    """The largest step of at most 1 that keeps x + step dx >= 0."""
    step = 1.0
    for i in range(len(x)):
        if dx[i] < 0.0 and x[i] + step * dx[i] < 0.0:
            step = -x[i] / dx[i]
    return step


@njit(cache=True)
def _factor(g, theta, weight):
    """The Cholesky factor of g diag(1 / theta) g' + diag(weight)."""
    m, n = g.shape
    f = np.zeros((m, m))
    for r in range(m):
        scaled = g[r] / theta
        for q in range(r, m):
            total = 0.0
            for i in range(n):
                total += scaled[i] * g[q, i]
            f[q, r] = total
        f[r, r] += weight[r]
    for r in range(m):
        top = f[r, r]
        for q in range(r):
            f[r, r] -= f[r, q] * f[r, q]
        f[r, r] = np.sqrt(max(f[r, r], 1e-14 * top))
        for t in range(r + 1, m):
            for q in range(r):
                f[t, r] -= f[t, q] * f[r, q]
            f[t, r] /= f[r, r]
    return f


@njit(cache=True)
def _solve(f, x):
    x = x.copy()
    m = len(x)
    for r in range(m):
        for q in range(r):
            x[r] -= f[r, q] * x[q]
        x[r] /= f[r, r]
    for r in range(m - 1, -1, -1):
        for q in range(r + 1, m):
            x[r] -= f[q, r] * x[q]
        x[r] /= f[r, r]
    return x
