"""Geometry and painting helpers.

Everything is authored in "sheet units": x is pixels from the character's centre
line (+x is her left), y is depth in pixels as seen in the side view (+y = back)
and p is the pixel row of the reference sheet, which grows downwards.
to_world() turns that into metres with Z up.
"""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter, map_coordinates

Y0, GROUND, SCALE = 757.0, 1003.0, 1 / 620.0
PI = np.pi
DRAFT = False                       # half-size textures, for quick previews


def to_world(P):
    P = np.asarray(P, float)
    return np.stack([P[..., 0], P[..., 1] - Y0, GROUND - P[..., 2]], -1) * SCALE


# ------------------------------------------------------------------ curves
def curve(table):
    """Monotone interpolation of a table whose first column is the parameter."""
    t = np.asarray(table, float)
    t = t[np.argsort(t[:, 0])]
    f = PchipInterpolator(t[:, 0], t[:, 1:] if t.shape[1] > 2 else t[:, 1], axis=0)
    lo, hi = t[0, 0], t[-1, 0]
    return lambda q: f(np.clip(q, lo, hi))


def spline(pts, n, even=True):
    """n points along a smooth curve through pts, spaced by arc length."""
    pts = np.asarray(pts, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1) ** .75)]
    if len(pts) == 2:
        return pts[0] + (pts[1] - pts[0]) * np.linspace(0, 1, n)[:, None]
    f = CubicSpline(d / d[-1], pts)
    if not even:
        return f(np.linspace(0, 1, n))
    q = f(np.linspace(0, 1, 40 * len(pts)))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    return f(np.interp(np.linspace(0, s[-1], n), s, np.linspace(0, 1, 40 * len(pts))))


def sm(e0, e1, x):
    t = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def band(v, lo, hi, s=0.45):
    return sm(lo - s, lo + s, v) * (1 - sm(hi - s, hi + s, v))


def bump(x, c, w):
    return np.exp(-((np.asarray(x, float) - c) / w) ** 2)


def hexc(h):
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float) / 255


def mix(a, b, t):
    return a + (b - a) * np.asarray(t)[..., None]


# ------------------------------------------------------------------ meshes
def _flip(F, UV):
    """Reverse the winding. Triangles are stored with -1 in the last slot."""
    t = F[:, 3] < 0
    F, UV = F[:, ::-1].copy(), UV[:, ::-1].copy()
    F[t], UV[t] = np.roll(F[t], -1, 1), np.roll(UV[t], -1, 1)
    return F, UV


class Mesh:
    """Vertices (sheet units), faces, per-corner UVs, weights, shape keys, normals."""

    def __init__(self, V, F, UV=None, W=None, keys=None, N=None):
        self.V = np.asarray(V, float)
        self.F = np.asarray(F, int)
        self.UV = np.zeros((len(self.F), 4, 2)) if UV is None else np.asarray(UV, float)
        self.W, self.keys, self.N = W or {}, keys or {}, N

    def weight(self, fn):
        self.W = {k: np.broadcast_to(np.asarray(v, float), len(self.V)).copy() for k, v in fn(self.V).items()}
        return self

    def flipped(self):
        self.F, self.UV = _flip(self.F, self.UV)
        return self

    def mirror(self):
        sw = lambda n: n.replace('Left', '@').replace('Right', 'Left').replace('@', 'Right')
        m = [-1, 1, 1]
        F, UV = _flip(self.F, self.UV)
        return Mesh(self.V * m, F, UV, {sw(k): v.copy() for k, v in self.W.items()},
                    {k: v * m for k, v in self.keys.items()}, None if self.N is None else self.N * m)


def join(ms):
    n, off = sum(len(m.V) for m in ms), 0
    V, F, UV, W, N = [], [], [], {}, []
    keys = {k: [] for m in ms for k in m.keys}
    for m in ms:
        V.append(m.V)
        F.append(np.where(m.F >= 0, m.F + off, -1))
        UV.append(m.UV)
        for k, w in m.W.items():
            W.setdefault(k, np.zeros(n))[off:off + len(m.V)] = w
        for k in keys:
            keys[k].append(m.keys.get(k, m.V))
        if any(q.N is not None for q in ms):
            N.append(m.N if m.N is not None else normals(m))
        off += len(m.V)
    return Mesh(np.concatenate(V), np.concatenate(F), np.concatenate(UV), W,
                {k: np.concatenate(v) for k, v in keys.items()}, np.concatenate(N) if N else None)


def both(m):
    return join([m, m.mirror()])


def normals(m):
    """Area-weighted vertex normals."""
    V, F = m.V, m.F
    N = np.zeros_like(V)
    t = F[:, 3] < 0
    q, r = F[~t], F[t][:, :3]
    nq = np.cross(V[q[:, 2]] - V[q[:, 0]], V[q[:, 3]] - V[q[:, 1]])
    nr = np.cross(V[r[:, 1]] - V[r[:, 0]], V[r[:, 2]] - V[r[:, 0]])
    for c in range(4):
        np.add.at(N, q[:, c], nq)
    for c in range(3):
        np.add.at(N, r[:, c], nr)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)


def grid(P, closed=False, cap0=False, cap1=False):
    """P[rows, cols, 3] -> Mesh. closed wraps the columns; caps close the ends."""
    P = np.asarray(P, float)
    R, C = P.shape[:2]
    cc = C if closed else C - 1
    r, c = np.meshgrid(np.arange(R - 1), np.arange(cc), indexing='ij')
    r, c = r.ravel(), c.ravel()
    d = (c + 1) % C
    F = np.stack([r * C + c, r * C + d, (r + 1) * C + d, (r + 1) * C + c], 1)
    u0, u1, v0, v1 = c / cc, (c + 1) / cc, 1 - r / (R - 1), 1 - (r + 1) / (R - 1)
    UV = np.stack([np.stack([u0, v0], 1), np.stack([u1, v0], 1), np.stack([u1, v1], 1), np.stack([u0, v1], 1)], 1)
    V = P.reshape(-1, 3)
    for on, k in ((cap0, 0), (cap1, R - 1)):
        if on:
            V = np.r_[V, P[k].mean(0)[None]]
            j = np.arange(cc)
            a, b, m = k * C + j, k * C + (j + 1) % C, np.full(cc, len(V) - 1)
            f = np.stack([m, b, a, -np.ones(cc, int)] if k == 0 else [m, a, b, -np.ones(cc, int)], 1)
            uv = np.zeros((cc, 4, 2))
            uv[..., 0], uv[..., 1] = ((j + .5) / cc)[:, None], 1.0 if k == 0 else 0.0
            F, UV = np.r_[F, f], np.r_[UV, uv]
    return Mesh(V, F, UV)


def orient(m, centre=None):
    """Make the faces point away from a centre (a point, or one point per vertex)."""
    c = m.V.mean(0) if centre is None else np.asarray(centre, float)
    if ((m.V - c) * normals(m)).sum() < 0:
        m.flipped()
    return m


def thicken(m, t):
    """Turn a sheet into a thin solid by adding an inner skin and a rim."""
    n = len(m.V)
    t = np.broadcast_to(np.asarray(t, float), n)[:, None]
    Vi = m.V - normals(m) * t
    Fi, UVi = _flip(np.where(m.F >= 0, m.F + n, -1), m.UV)
    a, b, ua, ub = [], [], [], []
    for i in range(4):
        j = (i + 1) % 4
        s, e = m.F[:, i], m.F[:, j]
        tri = m.F[:, 3] < 0
        if i == 2:
            e = np.where(tri, m.F[:, 0], e)
        ok = (s >= 0) & (e >= 0) & ~(tri & (i == 3))
        a.append(s[ok]); b.append(e[ok]); ua.append(m.UV[ok, i]); ub.append(m.UV[ok, j])
    a, b, ua, ub = map(np.concatenate, (a, b, ua, ub))
    edge = ~np.isin(a * n + b, b * n + a)
    a, b, ua, ub = a[edge], b[edge], ua[edge], ub[edge]
    F = np.r_[m.F, Fi, np.stack([b, a, a + n, b + n], 1)]
    UV = np.r_[m.UV, UVi, np.stack([ub, ua, ua, ub], 1)]
    return Mesh(np.r_[m.V, Vi], F, UV, {k: np.r_[w, w] for k, w in m.W.items()})


def ring4(xi, xo, yf, yb, a, nf=2.2, nb=None, yc=None):
    """Closed section from its four extents. a=0 front, pi/2 = +x side, pi = back."""
    s, c = np.sin(a), np.cos(a)
    e = np.where(c > 0, 2 / nf, 2 / (nb or nf))
    xc, yc = (xi + xo) / 2, (yf + yb) / 2 if yc is None else yc
    x = xc + (xo - xi) / 2 * np.sign(s) * np.abs(s) ** e
    y = yc + np.where(c > 0, yf - yc, yb - yc) * np.abs(c) ** e
    return x, y


def frames(path, ref):
    """Tangent, side and normal along a path; the normal stays close to ref."""
    T = np.gradient(path, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    ref = np.broadcast_to(np.asarray(ref, float), path.shape)
    N = ref - (ref * T).sum(1, keepdims=True) * T
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    return T, np.cross(T, N), N


def tube(path, ref, ru, rn, k=10, cap=True, power=1.0):
    """Swept ellipse: ru across, rn along ref. power < 1 squares the section off."""
    path = np.asarray(path, float)
    T, S, N = frames(path, ref)
    a = np.arange(k) * 2 * PI / k
    ru, rn = np.broadcast_to(ru, len(path)), np.broadcast_to(rn, len(path))
    f = lambda v: np.sign(v) * np.abs(v) ** power
    P = path[:, None] + S[:, None] * f(np.sin(a))[None, :, None] * ru[:, None, None] \
        + N[:, None] * f(np.cos(a))[None, :, None] * rn[:, None, None]
    m = grid(P, True, cap, cap)
    c = np.r_[np.repeat(path, k, 0), path[[0]], path[[-1]]] if cap else np.repeat(path, k, 0)
    m = orient(m, c)
    m.grid = P
    return m


def torus(ring, r, k=10):
    """Closed tube around a ring of points; r may vary along the ring."""
    ring = np.asarray(ring, float)
    c = ring.mean(0)
    t = np.roll(ring, -1, 0) - np.roll(ring, 1, 0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    o = ring - c
    o -= (o * t).sum(1, keepdims=True) * t
    o /= np.linalg.norm(o, axis=1, keepdims=True)
    b = np.cross(t, o)
    a = np.arange(k) * 2 * PI / k
    r = np.broadcast_to(r, len(ring))[:, None, None]
    P = ring[:, None] + r * (np.cos(a)[None, :, None] * o[:, None] + np.sin(a)[None, :, None] * b[:, None])
    m = grid(np.concatenate([P, P[:1]]), True)
    n = len(ring) * k
    m.F, m.V = np.where(m.F >= n, m.F - n, m.F), m.V[:n]
    return orient(m, np.repeat(ring, k, 0))


# ------------------------------------------------------------------ painting
class Sheet:
    """A traced drawing: folds and ink lines in sheet pixels, kept as crisp masks."""

    def __init__(self, x0, y0, x1, y1, scale=8):
        self.o, self.s = np.array([x0, y0], float), scale
        size = (int((x1 - x0) * scale), int((y1 - y0) * scale))
        self.shade, self.ink = Image.new('L', size), Image.new('L', size)

    def _pts(self, pts):
        return [tuple(q) for q in (np.asarray(pts, float) - self.o) * self.s]

    def fold(self, *polys, v=255):
        d = ImageDraw.Draw(self.shade)
        for pts in polys:
            p = np.asarray(pts, float)
            for _ in range(3):                       # corner cutting keeps tips fairly sharp
                q = np.roll(p, -1, 0)
                p = np.stack([p * .8 + q * .2, p * .2 + q * .8], 1).reshape(-1, 2)
            d.polygon(self._pts(p), fill=v)
        return self

    def line(self, *strokes, w=1.0, taper=(0, 0), v=255, img=None):
        d = ImageDraw.Draw(self.ink if img is None else img)
        for pts in strokes:
            p = spline(pts, max(24, 8 * len(pts)))
            t = np.gradient(p, axis=0)
            t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
            s = np.linspace(0, 1, len(p))
            r = np.full(len(p), w / 2)
            if taper[0]:
                r *= np.clip(s / taper[0], 0.05, 1) ** .7
            if taper[1]:
                r *= np.clip((1 - s) / taper[1], 0.05, 1) ** .7
            n = np.stack([-t[:, 1], t[:, 0]], 1) * r[:, None]
            d.polygon(self._pts(np.r_[p + n, (p - n)[::-1]]), fill=v)
        return self

    def done(self, soft=0.35):
        f = lambda im, s: gaussian_filter(np.asarray(im, np.float32) / 255, s * self.s)
        self.shade, self.ink = f(self.shade, soft), f(self.ink, .16)
        return self

    def __call__(self, x, y, which='shade'):
        im = getattr(self, which)
        return map_coordinates(im, [(y - self.o[1]) * self.s - .5, (x - self.o[0]) * self.s - .5],
                               order=1, mode='constant')


def bake(P, fn, w, h, closed):
    """Paint a texture by evaluating fn at the 3D position of every texel (2x2 samples).

    fn gets x, y, p (position), u, v (0..1 across and down) and nx, ny, np (normal)."""
    P = np.asarray(P, np.float32)
    if DRAFT:
        w, h = w // 2, h // 2
    dr = np.gradient(P, axis=0)
    dc = (np.roll(P, -1, 1) - np.roll(P, 1, 1)) / 2 if closed else np.gradient(P, axis=1)
    N = np.cross(dr, dc)
    N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-9)
    if (N * (P - P.mean((0, 1)))).sum() < 0:
        N = -N
    A = np.concatenate([P, N.astype(np.float32)], 2)
    if closed:
        A = np.concatenate([A, A[:, :1]], 1)
    R, C = A.shape[:2]
    ss = 1 if DRAFT else 2
    u = ((np.arange(w * ss) + .5) / (w * ss) * (C - 1)).astype(np.float32)
    v = ((np.arange(h * ss) + .5) / (h * ss) * (R - 1)).astype(np.float32)
    ci, ri = np.minimum(u.astype(int), C - 2), np.minimum(v.astype(int), R - 2)
    fu, fv = (u - ci)[None, :, None], (v - ri)[:, None, None]

    def strip(r0):
        k = slice(r0, r0 + 32)
        L = A[ri[k]] * (1 - fv[k]) + A[ri[k] + 1] * fv[k]
        Q = L[:, ci] * (1 - fu) + L[:, ci + 1] * fu
        U, V = np.meshgrid(u / (C - 1), v[k] / (R - 1))
        q = SimpleNamespace(x=Q[..., 0], y=Q[..., 1], p=Q[..., 2], u=U, v=V,
                            nx=Q[..., 3], ny=Q[..., 4], np=Q[..., 5])
        return np.clip(fn(q), 0, 1).reshape(-1, ss, w, ss, 3).mean((1, 3))
    with ThreadPoolExecutor() as ex:
        return np.concatenate(list(ex.map(strip, range(0, h * ss, 32))))


def flat(q, col):
    return np.broadcast_to(np.asarray(col, np.float32), q.x.shape + (3,)).copy()
