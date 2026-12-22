"""Geometry helpers.

Everything is authored in "sheet units": x is pixels from the character's centre
line, y is depth in pixels (side view, +y = back) and p is the pixel row of the
reference sheet (down is positive). to_world() turns that into metres, Z up.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline

Y0, GROUND, SCALE = 757.0, 1003.0, 1 / 620.0


def to_world(P):
    P = np.asarray(P, float)
    return np.stack([P[..., 0], P[..., 1] - Y0, GROUND - P[..., 2]], -1) * SCALE


def curve(xs, ys):
    f = PchipInterpolator(xs, ys, axis=0)
    lo, hi = xs[0], xs[-1]
    return lambda t: f(np.clip(t, lo, hi))


def spline(pts, n):
    pts = np.asarray(pts, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    return CubicSpline(d / d[-1], pts)(np.linspace(0, 1, n))


def sm(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def band(v, lo, hi, s=0.45):
    return sm(lo - s, lo + s, v) * (1 - sm(hi - s, hi + s, v))


def hexc(h):
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float) / 255


def mix(a, b, t):
    return a + (b - a) * np.asarray(t)[..., None]


class Mesh:
    """Vertices in sheet units, faces, per-corner UVs, per-vertex weights."""

    def __init__(self, V, F, UV, W=None, keys=None):
        self.V, self.F, self.UV = np.asarray(V, float), F, UV
        self.W = W or {}
        self.keys = keys or {}

    def weight(self, fn):
        self.W = {k: np.broadcast_to(v, len(self.V)).astype(float).copy() for k, v in fn(self.V).items()}
        return self

    def mirror(self):
        V = self.V * [-1, 1, 1]
        sw = lambda n: n.replace('Left', '@').replace('Right', 'Left').replace('@', 'Right')
        return Mesh(V, [f[::-1] for f in self.F], [u[::-1] for u in self.UV],
                    {sw(k): v.copy() for k, v in self.W.items()},
                    {k: v * [-1, 1, 1] for k, v in self.keys.items()})


def join(ms):
    V, F, UV, W, off = [], [], [], {}, 0
    n = sum(len(m.V) for m in ms)
    keys = {k: [] for m in ms for k in m.keys}
    for m in ms:
        V.append(m.V)
        F += [tuple(i + off for i in f) for f in m.F]
        UV += m.UV
        for k, w in m.W.items():
            W.setdefault(k, np.zeros(n))[off:off + len(m.V)] = w
        for k in keys:
            keys[k].append(m.keys.get(k, m.V))
        off += len(m.V)
    return Mesh(np.concatenate(V), F, UV, W, {k: np.concatenate(v) for k, v in keys.items()})


def grid(P, closed=False, cap0=False, cap1=False, flip=False, uv=None):
    """P[rows, cols, 3] -> Mesh. closed wraps the columns."""
    R, C = P.shape[:2]
    V = P.reshape(-1, 3)
    F, UV = [], []
    cc = C if closed else C - 1
    if uv is None:
        U = lambda r, c: (c / cc, 1 - r / (R - 1))
    else:
        U = lambda r, c: tuple(uv[r, c])
    for r in range(R - 1):
        for c in range(cc):
            c2 = (c + 1) % C
            F.append((r * C + c, r * C + c2, (r + 1) * C + c2, (r + 1) * C + c))
            UV.append([U(r, c), U(r, c + 1) if uv is None else U(r, c2),
                       U(r + 1, c + 1) if uv is None else U(r + 1, c2), U(r + 1, c)])
    V = list(V)
    for on, r in ((cap0, 0), (cap1, R - 1)):
        if on:
            V.append(P[r].mean(0))
            k = len(V) - 1
            for c in range(cc):
                a, b = r * C + c, r * C + (c + 1) % C
                f, u = [k, b, a], [U(r, c)] * 3
                if r:
                    f = [k, a, b]
                F.append(tuple(f))
                UV.append(u)
    if flip:
        F, UV = [f[::-1] for f in F], [u[::-1] for u in UV]
    return Mesh(np.array(V), F, UV)


def normals(V, F):
    """Area-weighted vertex normals for a mix of triangles and quads."""
    N = np.zeros_like(V)
    for k in (3, 4):
        f = np.array([q for q in F if len(q) == k], int)
        if not len(f):
            continue
        n = np.cross(V[f[:, 2]] - V[f[:, 0]], V[f[:, -1]] - V[f[:, 1]]) if k == 4 \
            else np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]])
        for c in range(k):
            np.add.at(N, f[:, c], n)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)


def orient(m, centre=None):
    """Flip faces so that they point away from the mesh's (or given) centre.
    Winding is judged in sheet space, where p points down (a left-handed frame)."""
    c = m.V.mean(0) if centre is None else np.asarray(centre)
    N = normals(m.V, m.F)
    if ((m.V - c) * N).sum() < 0:
        m.F = [f[::-1] for f in m.F]
        m.UV = [u[::-1] for u in m.UV]
    return m


def thicken(m, t):
    """Turn a sheet into a thin solid by adding an inner skin and a rim."""
    n = len(m.V)
    Vi = m.V - normals(m.V, m.F) * t
    F = list(m.F) + [tuple(i + n for i in f[::-1]) for f in m.F]
    UV = list(m.UV) + [u[::-1] for u in m.UV]
    edges = {}
    for f, u in zip(m.F, m.UV):
        for i in range(len(f)):
            j = (i + 1) % len(f)
            edges[(f[i], f[j])] = (u[i], u[j])
    for (a, b), (ua, ub) in edges.items():
        if (b, a) not in edges:
            F.append((b, a, a + n, b + n))
            UV.append([ub, ua, ua, ub])
    return Mesh(np.concatenate([m.V, Vi]), F, UV,
                {k: np.r_[w, w] for k, w in m.W.items()})


def superring(cx, hw, yf, yb, cy, n, a, nb=None):
    """Closed section: a=0 front, pi/2 = +x side, pi = back."""
    s, c = np.sin(a), np.cos(a)
    e = np.where(c > 0, 2 / n, 2 / (nb or n))
    x = cx + hw * np.sign(s) * np.abs(s) ** e
    d = np.where(c > 0, cy - yf, yb - cy)
    return x, cy - d * np.sign(c) * np.abs(c) ** e


def frames(path, ref):
    """Tangent / side / normal along a path; normal stays close to ref."""
    T = np.gradient(path, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    ref = np.broadcast_to(np.asarray(ref, float), path.shape)
    N = ref - (ref * T).sum(1, keepdims=True) * T
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    return T, np.cross(T, N), N


def tube(path, ref, ru, rn, k=10, cap=True, disp=None):
    path = np.asarray(path, float)
    T, S, N = frames(path, ref)
    a = np.arange(k) * 2 * np.pi / k
    ru, rn = np.broadcast_to(ru, len(path)), np.broadcast_to(rn, len(path))
    rr = 1 if disp is None else disp
    P = path[:, None] + (S[:, None] * (np.sin(a) * rr)[..., None] * ru[:, None, None]
                         + N[:, None] * (np.cos(a) * rr)[..., None] * rn[:, None, None])
    m = grid(P, True, cap, cap)
    # make outward
    c = path[:, None] - P
    q = normals(m.V, m.F)[:P.shape[0] * k].reshape(P.shape)
    if (q * c).sum() > 0:
        m.F = [f[::-1] for f in m.F]
        m.UV = [u[::-1] for u in m.UV]
    m.grid = P
    return m


def bake(P, fn, w, h, closed):
    """Paint a texture by evaluating fn at the 3D position of every texel (2x2 supersampled)."""
    P = np.asarray(P, np.float32)
    if closed:
        P = np.concatenate([P, P[:, :1]], 1)
    R, C = P.shape[:2]
    ss = 2
    u = ((np.arange(w * ss) + .5) / (w * ss) * (C - 1)).astype(np.float32)
    v = ((np.arange(h * ss) + .5) / (h * ss) * (R - 1)).astype(np.float32)
    ci, ri = np.minimum(u.astype(int), C - 2), np.minimum(v.astype(int), R - 2)
    fu, fv = (u - ci)[None, :, None], (v - ri)[:, None, None]

    def strip(r0):
        k = slice(r0, r0 + 32)
        a, b, t = P[ri[k]], P[ri[k] + 1], fv[k]
        L = a * (1 - t) + b * t
        Q = L[:, ci] * (1 - fu) + L[:, ci + 1] * fu
        U, W = np.meshgrid(u / (C - 1), v[k] / (R - 1))
        img = np.clip(fn(Q[..., 0], Q[..., 1], Q[..., 2], U, W), 0, 1)
        return img.reshape(-1, ss, w, ss, 3).mean((1, 3))
    with ThreadPoolExecutor() as ex:
        return np.concatenate(list(ex.map(strip, range(0, h * ss, 32))))
