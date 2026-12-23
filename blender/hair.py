"""Hair: a smooth cap that is pulled into two ties, layered locks over it, and a bob below.

Locks are lens-shaped ribbons between two traced edge curves. Most of them live on the
hair volume H, addressed by (x, row) at the front or (angle, row) elsewhere."""
import numpy as np
from scipy.ndimage import map_coordinates

import rig
from geo import *

BASE, SHADE, LINE = hexc('f4e9e5'), hexc('e4d6d6'), hexc('a08c94')
TIP, TIP_LT, UNDER, DEEP = hexc('c4aee3'), hexc('dfcbee'), hexc('b7a5d2'), hexc('a591c4')
CX = 763.0

# ------------------------------------------------------------------ volume
VOL = curve([  # row, half width, front, back, centre, narrowing in front of the ears
    [7.4, 1.5, 757, 770, 763, 0], [8.1, 11, 749, 779, 763, 0], [9.5, 19, 743.5, 786, 763, 0], [12, 28.5, 735, 794, 763, .02],
    [17, 38, 722.5, 804, 763, .05], [24, 45.5, 711, 813, 764, .11], [33, 52, 700.5, 820.5, 766, .16], [44, 57, 691.8, 827, 768, .19],
    [55, 59.8, 686.6, 831, 770, .195], [65, 61.5, 684, 834, 770, .195], [80, 64, 682, 837, 768, .20], [95, 66, 683, 839, 767, .21],
    [110, 67.6, 686, 840, 766, .22], [125, 67, 691, 838, 766, .22], [135, 64.6, 696, 834, 766, .20], [145, 60.6, 702, 827, 766, .16],
    [155, 56, 708, 820, 766, .12], [172, 50, 716, 811, 766, .10]])
PH, PR = np.linspace(0, PI, 241), np.linspace(7.4, 172, 412)


def _volume():
    X, Y = np.zeros((len(PR), len(PH))), np.zeros((len(PR), len(PH)))
    for i, q in enumerate(PR):
        hw, yf, yb, cy, k = VOL(q)
        x, y = ring4(-hw, hw, yf, yb, PH, 2.12, 2.25, yc=cy)
        x = x * (1 - 1.12 * k * (1 - sm(744, 793, y)))
        # Hair is drawn out into a shallow cone where it is gathered into the tie
        d = np.sqrt(((y - rig.TIE[1]) / 15) ** 2 + ((q - rig.TIE[2]) / 13) ** 2)
        X[i], Y[i] = x + 4 * np.exp(-d ** 1.3) * (x > 25), y
    k = sm(11, 20, PR)[:, None]
    return tuple(A + (gaussian_filter(A, (2.5, 1)) - A) * k for A in (X, Y))


VX, VY = _volume()


def _vol_normals():
    P = np.stack([VX, VY, np.broadcast_to(PR[:, None], VX.shape)], -1)
    n = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9)
    return n * np.sign((n * (P - [0, CX, 90])).sum(2, keepdims=True))


VN = _vol_normals()


def _at(A, phi, p):
    return map_coordinates(A, [(p - PR[0]) / (PR[1] - PR[0]), np.abs(phi) / PH[1]], order=1, mode='nearest')


def vol(phi, p, off=0.0):
    """Point and normal on the hair volume. Negative angles are her right side."""
    phi, p, off = np.broadcast_arrays(np.asarray(phi, float), np.asarray(p, float), np.asarray(off, float))
    phi = (phi + PI) % (2 * PI) - PI
    s = np.where(phi < 0, -1.0, 1.0)
    P = np.stack([_at(VX, phi, p) * s, _at(VY, phi, p), p], -1)
    N = np.stack([_at(VN[..., 0], phi, p) * s, _at(VN[..., 1], phi, p), _at(VN[..., 2], phi, p)], -1)
    N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-9)
    return P + N * off[..., None], N


def phi_x(x, p):
    """Angle at which the front half of the volume has a given x."""
    x, p = np.broadcast_arrays(np.asarray(x, float), np.asarray(p, float))
    out = np.zeros(x.shape)
    half = len(PH) // 2 - 6
    for i in np.ndindex(x.shape):
        row = map_coordinates(VX, [np.full(half, (p[i] - PR[0]) / (PR[1] - PR[0])), np.arange(half)], order=1, mode='nearest')
        out[i] = np.sign(x[i]) * np.interp(abs(x[i]), np.maximum.accumulate(row), PH[:half])
    return out


# ------------------------------------------------------------------ locks
class Lock:
    def __init__(self, G, N, lift=0.0, t=2.2, under=1.0, wrap=False, **paint):
        """G, N: centre surface and its normals, [rows, columns, 3]; columns run from edge to edge."""
        n, k = G.shape[:2]
        u = np.linspace(0, 1, k)
        w = np.linalg.norm(np.diff(G, axis=1), axis=2).sum(1)
        self.w, self.paint, self.N = w, paint, N
        prof = np.sqrt(np.clip(1 - (2 * u - 1) ** 2, 0, 1))[None, :, None]
        size = np.minimum(1, w / 9)[:, None, None] ** .8
        lift = np.broadcast_to(lift, n)[:, None, None]
        out, inn = G + N * (lift + t * size * prof), G + N * (lift - under * size * prof)
        P = np.concatenate([out, inn[:, -2:0:-1]], 1)
        m = grid(P, True, True, True)
        cols, v = P.shape[1], np.linspace(0, 1, n)
        # Outer faces use the painted cell, the underside a plain strip beside it
        q = (n - 1) * cols
        j = np.tile(np.arange(cols), n - 1)
        r = np.repeat(np.arange(n - 1), cols)
        top = j < k - 1
        back = lambda i: .04 + .8 * (cols - i) / (k - 1) if wrap else np.full(len(i), .94)
        ua, ub = np.where(top, .04 + .8 * j / (k - 1), back(j)), np.where(top, .04 + .8 * (j + 1) / (k - 1), back(j + 1))
        va, vb = 1 - v[r], 1 - v[r + 1]
        m.UV[:q] = np.stack([np.stack([ua, va], 1), np.stack([ub, va], 1), np.stack([ub, vb], 1), np.stack([ua, vb], 1)], 1)
        m.UV[q:, :, 0] = .94
        c = np.concatenate([np.repeat(G.mean(1)[:, None], cols, 1).reshape(-1, 3), G.mean(1)[[0, -1]]])
        self.mesh, self.outer = orient(m, c), out
        self.volN = np.concatenate([np.concatenate([N, N[:, -2:0:-1]], 1).reshape(-1, 3), N.mean(1)[[0, -1]]])

    def weight(self, fn):
        self.mesh.weight(fn)
        return self


def _edges(A, B, n):
    """Resample two edge curves so that rows run straight across."""
    return spline(A, n), spline(B, n)


def lock_vol(A, B, n=26, k=9, by='phi', **kw):
    """A, B: edge points (angle in degrees or x, row, offset) on the hair volume."""
    pad = lambda E: np.array([tuple(q) + (0,) * (3 - len(q)) for q in E], float)
    A, B = _edges(pad(A), pad(B), n)
    u = np.linspace(0, 1, k)[None, :, None]
    Q = A[:, None] * (1 - u) + B[:, None] * u
    phi = np.radians(Q[..., 0]) if by == 'phi' else phi_x(Q[..., 0], Q[..., 1])
    G, N = vol(phi, Q[..., 1], Q[..., 2])
    return Lock(G, N, **kw)


def lock_xyz(A, B, n=30, k=9, belly=1.5, axis=(0, CX), **kw):
    A, B = _edges(A, B, n)
    u = np.linspace(0, 1, k)[None, :, None]
    G = A[:, None] * (1 - u) + B[:, None] * u
    c = G.mean(1)
    N = np.stack([c[:, 0] - axis[0], c[:, 1] - axis[1], np.zeros(n)], 1)
    s, T = B - A, np.gradient(c, axis=0)
    m = np.cross(s, T)
    bad = np.linalg.norm(m, axis=1) < 1e-3
    m[bad] = N[bad]
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    m *= np.sign((m * N).sum(1, keepdims=True))
    # Average along the lock so the last few rows, where the edges meet, stay stable
    for _ in range(4):
        m = (np.r_[m[:1], m[:-1]] + m + np.r_[m[1:], m[-1:]]) / 3
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    w = np.linalg.norm(s, axis=1)[:, None, None]
    G = G + m[:, None] * (sm(0, .3, np.linspace(0, 1, n))[:, None, None] * belly * np.minimum(1, w / 20) * (1 - (2 * u - 1) ** 2))
    N = m[:, None] + .5 * (2 * u - 1) * (s / np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-6))[:, None] * np.minimum(1, w / 20)
    return Lock(G, N / np.linalg.norm(N, axis=2, keepdims=True), **kw)


# ------------------------------------------------------------------ painting
# Lines traced from the three views: x from the head's centre at the front and back, depth at the side
FRONT, SIDE, BACK = Sheet(-75, 0, 75, 172, 8), Sheet(670, 0, 855, 172, 8), Sheet(-75, 0, 75, 172, 8)
FRONT.line([(-19.5, 42), (-23.5, 52.5), (-26.5, 65), (-28.5, 77.5), (-30.5, 87.5), (-31.5, 94)], [(-3.5, 24), (-9.5, 33.8), (-13.5, 45), (-15.5, 57.5), (-16.6, 68), (-17.4, 79)],
           [(6.1, 24), (10.5, 32.5), (13, 44), (14.3, 55), (15.5, 67.5), (17.4, 80)], [(18.5, 30), (23, 41), (25.5, 53.8), (26.1, 67.5), (27.6, 80)], w=.85, taper=(.5, .15))
FRONT.line([(-10.5, 77.5), (-9.5, 85), (-7, 94), (-4.8, 99)], [(3.5, 62), (3.6, 78), (5.4, 90)], [(12, 60), (12.4, 76), (12, 88)], [(-7, 40), (-8.6, 52), (-9, 63)], w=.6, taper=(.6, .4))
FRONT.fold([(-3, 20.4), (-9.5, 20.2), (-15, 25), (-19, 31), (-14.5, 27.5), (-9, 23.6)], [(4, 20.4), (11.5, 20.2), (18, 27), (22, 32.5), (16, 28), (10, 23.6)], v=255)
FRONT.fold([(-26.6, 66), (-28.4, 78), (-30, 90), (-26.5, 86), (-26, 76)], [(-16.6, 62), (-17.8, 76), (-18, 88), (-15.6, 82), (-15.5, 72)], [(15.4, 62), (16.4, 76), (16, 88), (18.6, 82), (17.4, 72)],
           [(26, 66), (26.4, 80), (25, 90), (29, 86), (27.6, 76)], v=120)
SIDE.line([(785, 78), (788.8, 90), (792, 106), (793, 118.8), (791, 132.5), (783.8, 145), (774, 153.6)], [(800, 63), (805, 75), (808, 91), (807.5, 112.5), (806, 130), (800, 140), (789, 150)],
          [(820.6, 106), (819.4, 125), (816, 138.8), (802, 150.5)], [(830.6, 112.5), (830, 126), (825, 138.8), (812.5, 150)], w=.9, taper=(.2, .1))
SIDE.line([(787, 122.5), (785.6, 132.5), (781, 143.8)], [(795, 63), (795.6, 75), (794.4, 88)], [(777, 88), (782, 100), (784, 112)], [(797, 100), (800, 116), (798.5, 130)], [(813, 84), (815, 98), (813.6, 114)],
          [(824, 80), (827, 94), (826, 108)], [(733, 30), (736, 48), (737, 66)], [(745, 62), (745.5, 78), (742.5, 96), (737.5, 114)], [(731, 100), (730, 118), (729, 134)], w=.6, taper=(.5, .5))
_b = [[(-36, 76), (-36, 86), (-34.5, 100), (-32.5, 115), (-27.5, 130), (-21, 140), (-11, 152)], [(-21, 104), (-19.7, 117.5), (-16, 132.5), (-8.5, 146), (1, 153.4)],
      [(-46.6, 109), (-43.5, 125), (-37.5, 140), (-26, 148.8), (-12, 153)], [(-57.5, 102.5), (-57.9, 115), (-56, 128.8), (-49.7, 142.5), (-41, 150)]]
BACK.line(*_b, *[[(-x + .8 * np.sin(p * .1), p) for x, p in l] for l in _b], w=.9, taper=(.2, .1))
BACK.line([(-5.4, 81), (-4.7, 95), (-2.4, 111), (2.6, 126)], [(18.8, 81), (18.2, 97.5), (15.4, 112.5), (11.4, 125), (5.4, 136), (3.8, 147)], [(-5.4, 119), (-2.4, 132.5), (3.6, 147)], w=.9, taper=(.12, .2))
BACK.line([(-24.7, 82), (-25.5, 92.5), (-24.7, 105)], [(-48.5, 70), (-49.7, 82.5), (-50.4, 95), (-49.7, 107.5)], [(35.3, 76), (36.5, 90), (36.4, 104)], [(52.4, 92), (51.4, 106), (48.4, 120)],
          [(-.4, 84), (-1, 99), (.4, 112)], [(26, 88), (26.6, 101), (25, 115)], w=.65, taper=(.3, .6))
for _s in (FRONT, SIDE, BACK):
    _s.done(.6)

# White highlights, traced as ragged patches
GF, GS, GB = Sheet(-75, 30, 75, 70, 8), Sheet(670, 30, 855, 70, 8), Sheet(-75, 30, 75, 70, 8)
_g = [(-23, 46), (-19, 44.6), (-15.6, 45.6), (-15.6, 53), (-17, 51), (-18, 56), (-19.6, 52), (-21, 55), (-22.4, 51)]
GF.fold(_g, [(-11.4, 47), (-8.4, 46.4), (-7, 47.4), (-7, 55), (-8.2, 53), (-9.2, 58), (-10.6, 53)], [(4.4, 48), (8, 47), (8.6, 48), (8.4, 56), (7.2, 53.6), (6, 58), (5, 54)],
        [(12.6, 46.8), (17, 45.6), (21, 46.4), (20.8, 53), (19.4, 51), (18, 57), (16.6, 52.4), (15, 55), (13.4, 51.6)], [(26.8, 45.4), (31.6, 45.2), (31.6, 51), (30, 49.6), (28.8, 53.6), (27.4, 50)])
GS.fold([(700.6, 45), (704.6, 44), (708, 45), (707.4, 52), (706, 50), (704.4, 55), (702.6, 50.6)], [(731.6, 46), (738, 44.4), (746.6, 45), (746.8, 53), (744.4, 51), (742.6, 57), (740, 52), (737.6, 56), (735.4, 51.4), (733, 54)])
GB.fold([(-24.4, 45.4), (-18, 44.6), (-9, 47.4), (-7, 48.4), (-8.4, 55), (-11, 53), (-13.4, 57.6), (-15.4, 54), (-19.6, 56.4), (-22.6, 52)], [(11, 48), (14, 46.8), (17.4, 48), (18.4, 57), (16, 54), (14.6, 57.6), (12.4, 53)],
        [(22.4, 47), (26, 46.6), (26.4, 52), (24.6, 50.6), (23.4, 53.6)], [(-33, 37), (-29.4, 34.6), (-27.4, 37), (-30, 41), (-32.4, 40.6)], [(33.6, 42), (38, 40.4), (40, 44), (37, 47), (34.4, 46)])
for _s in (GF, GS, GB):
    _s.done(.5)

CELL = (128, 512)


def project(x, y, p, ny, sheets, which='shade'):
    """Look a traced drawing up from the view that faces the surface."""
    f, b = sm(.42, .62, -ny), sm(.42, .62, ny)
    return sheets[0](x, p, which) * f + sheets[1](y, p, which) * (1 - f - b) + sheets[2](x, p, which) * b


def paint_lock(L, seed):
    """One atlas cell, painted from the position and direction of every texel."""
    rng = np.random.default_rng(seed)
    W, H = CELL
    if DRAFT_():
        W, H = W // 2, H // 2
    o = L.outer
    n, k = o.shape[:2]
    uu, vv = (np.arange(W) + .5) / W, (np.arange(H) + .5) / H
    u, v = np.meshgrid(np.clip((uu - .04) / .8, 0, 1), vv)
    at = lambda A: map_coordinates(A, [v * (n - 1), u * (k - 1)], order=1)
    x, y, p = (at(o[..., i]) for i in range(3))
    w = np.interp(v, np.linspace(0, 1, n), L.w)
    kw = L.paint
    base, shade = kw.get('base', BASE), kw.get('shade', SHADE)
    c = flat(SimpleNamespace(x=x), base)
    ph = rng.uniform(0, 6.28, 3)
    s = .5 + .5 * np.sin(u * w * .5 + ph[0] + 1.5 * np.sin(v * 2.2 + ph[1]))
    c = mix(c, shade, kw.get('soft', .3) * sm(.6, 1, s))
    fold, ink = np.zeros(p.shape), np.zeros(p.shape)
    ny = at(L.N[..., 1])
    if kw.get('traced', True):
        fold, ink = (project(x, y, p, ny, (FRONT, SIDE, BACK), k) for k in ('shade', 'ink'))
    c = mix(c, shade * .97, fold * .9)
    # Purple grows from the tip, further along some strands than others
    if 'tip' in kw:
        p0, p1 = kw['tip']
        jag = 7 * np.sin(u * w * .8 + ph[1]) + 4 * np.sin(u * w * 1.9 + ph[2]) + 9 * np.abs(2 * u - 1) ** 3 * kw.get('rim', 1)
        t = sm(p0, p1, p + jag * kw.get('jag', 1))
        c = mix(c, kw.get('tipcol', TIP), t * kw.get('amt', 1))
        c = mix(c, TIP_LT, t * .6 * sm(.62, .9, s))
    if 'streak' in kw:
        a, b, cc = kw['streak']
        at_p = lambda E: np.interp(p, [r[1] for r in E], [r[0] for r in E])
        c = mix(c, cc, (p > a[0][1]) * (p < a[-1][1]) * band(x, at_p(a), at_p(b), .35))
    if kw.get('shine', True):
        c = mix(c, np.ones(3), .7 * project(x, y, p, ny, (GF, GS, GB)))
    e = np.minimum(u, 1 - u) * w
    c = mix(c, shade * .97, (1 - sm(.4, 2.0, e)) * .6 * sm(.1, .4, v))
    ink = np.maximum(ink * .75, (1 - sm(.3, .7, e)) * kw.get('edge', .5) * sm(.1, .4, v))
    for _ in range(kw.get('lines', 0)):
        a, l, u0 = rng.uniform(.05, .5), rng.uniform(.3, .5), rng.uniform(.2, .8)
        t = np.clip((v - a) / l, 0, 1)
        d = np.abs(u - u0 - .05 * np.sin(3 * v + ph[2])) * w
        ink = np.maximum(ink, (1 - sm(.1, .75, d / np.maximum(np.sin(PI * t), .05) ** .5)) * (t > 0) * (t < 1) * .55)
    c = mix(c, kw.get('ink', LINE), np.clip(ink, 0, 1))
    c = mix(c, kw.get('root', DEEP), kw.get('dark', 0) * (1 - sm(0, .35, v)))
    under = mix(np.broadcast_to(shade * .95, c.shape), kw.get('tipcol', TIP) * .95, sm(*kw['tip'], p) if 'tip' in kw else np.zeros(p.shape))
    return np.where((uu > .88)[None, :, None], under, c)


def DRAFT_():
    import geo
    return geo.DRAFT


def atlas(locks, cols=16):
    rows = -(-len(locks) // cols)
    cells, meshes = [], []
    for i, L in enumerate(locks):
        cells.append(paint_lock(L, i))
        r, c = divmod(i, cols)
        m = L.mesh
        m.UV = np.stack([(c + np.clip(m.UV[..., 0], .004, .996)) / cols, 1 - (r + 1 - np.clip(m.UV[..., 1], .004, .996)) / rows], -1)
        # Shade each lock mostly by the overall volume so the head reads as one form
        N = normals(m) * L.paint.get('own', .4) + L.volN * (1 - L.paint.get('own', .4))
        m.N = N / np.linalg.norm(N, axis=1, keepdims=True)
        meshes.append(m)
    h, w = cells[0].shape[:2]
    T = np.zeros((rows * h, cols * w, 3)) + BASE
    for i, c in enumerate(cells):
        r, k = divmod(i, cols)
        T[r * h:(r + 1) * h, k * w:(k + 1) * w] = c
    return join(meshes), T


# ------------------------------------------------------------------ weights
def side_w(side):
    return lambda V: rig.blend({'Head': np.ones(len(V))}, {side + 'HairSide': np.ones(len(V))}, sm(88, 140, V[:, 2]))


def bob_w(V):
    a = np.degrees(np.arctan2(np.abs(V[:, 0]), CX - V[:, 1]))
    b = sm(122, 162, a)
    l = sm(-9, 9, V[:, 0])
    w = {'HairBack': b, 'LeftHairBack': (1 - b) * l, 'RightHairBack': (1 - b) * (1 - l)}
    return rig.blend({'Head': np.ones(len(V))}, w, sm(80, 138, V[:, 2]))


def tail_w(V):
    d = np.linalg.norm(V - rig.TIE, axis=1)
    t = sm(16, 34, d)
    return rig.blend({'Head': np.ones(len(V))}, {'LeftHairTail': 1 - t, 'LeftHairTailTip': t}, sm(3, 9, d))


# ------------------------------------------------------------------ parts
CAP_EDGE = curve([[0, 66], [38, 66], [56, 72], [68, 90], [76, 101], [84, 98.5], [92, 92.5], [100, 84.5], [107, 76.5], [112, 68], [115, 60],
                  [118, 55.5], [122, 58.5], [130, 66], [140, 73], [160, 80], [176, 81.3], [180, 81.3]])


def cap():
    a = np.linspace(-PI, PI, 193)[:-1]
    t = np.linspace(0, 1, 42) ** 1.25
    lo = CAP_EDGE(np.degrees(np.abs(a)))
    front = 1 - sm(np.radians(60), np.radians(84), np.abs(a))
    G = []
    for q in t:
        p = 7.4 + (lo - 7.4) * q
        off = -4.5 * front * sm(12, 30, p) + .9 * sm(.94, 1, q) * (1 - front)
        y = vol(a, p)[0][:, 1]
        off = off - 4.6 * sm(62, 88, p) * (1 - sm(767, 785, y)) * (1 - front)
        off = off - 3.4 * sm(.86, 1, q) * sm(np.radians(140), np.radians(165), np.abs(a))        # tucked into the bob
        P, _ = vol(a, p, off)
        P[:, 2] += 1.7 * bump(P[:, 0], 0, 2.6) * band(P[:, 1], 733, 812, 12) * (1 - sm(14, 40, p))
        G.append(P)
    G = np.array(G)
    m = grid(G, True, True)
    m = orient(m, (0, 763, 70))
    m = thicken(m, 2.4)
    m.N = normals(m)
    return m, G


FI, SI, BI = Sheet(-70, 0, 70, 110, 10), Sheet(675, 0, 850, 110, 10), Sheet(-70, 0, 70, 110, 10)
FI.line([(-37.6, 23.5), (-44, 27), (-50, 33.5)], [(-39, 38.5), (-47, 43), (-55, 48.5)], [(-46, 54.3), (-52, 54), (-57, 53)], [(-48.5, 66), (-53, 60.5), (-57, 57)],
        [(-50.5, 76.5), (-56, 68), (-58.5, 60)], [(-42, 31), (-49, 37), (-56, 47)], w=.75, taper=(.5, .25))
FI.line([(26, 21), (38, 27), (47, 36), (57, 47.5)], [(40.5, 33), (49, 39.5), (57.5, 48.5)], [(42.5, 41), (50, 47.5), (57.5, 50.5)], [(46.5, 57), (52, 54.5), (57, 52.5)],
        [(49.5, 68), (55, 62.5), (58, 57)], [(51.5, 78), (56.5, 69), (59.5, 60)], w=.75, taper=(.5, .25))
SI.line([(763, 10), (776, 15.5), (788, 26), (798.5, 41)], [(739, 19), (753, 20.5), (771, 28), (786, 38.5), (793, 45.5)], [(759, 36), (771, 41), (784, 45.2), (793, 47)],
        [(749, 34), (753, 35.5), (758, 37.8)], [(750, 57), (765, 56), (780, 53), (792, 51)], [(752, 51), (760, 52.5), (770, 52)], [(761, 73.5), (775, 69), (786, 62.5), (794, 56)],
        [(766, 79), (778, 72.5), (788, 64), (795, 57.5)], [(771, 68), (782, 63.5), (791, 57.5)], [(752, 58), (760, 70), (767, 85), (770, 91)],
        [(751, 71), (757, 79), (764, 88.5)], [(751, 77), (757, 84), (763, 91)], [(751, 83), (756, 88), (761, 93.5)], [(750, 89), (755, 92), (759, 95.5)], [(752, 64), (758, 73), (765, 86)],
        [(796, 14), (802, 23), (805, 32), (804, 40)], [(808, 22), (810.5, 30), (809, 40)], [(818, 37), (814, 41), (811, 45)], [(829, 51), (820, 49.5), (812, 47.5)],
        [(832, 63), (823, 57), (813, 50)], w=.75, taper=(.45, .2))
SI.fold([(750, 60), (757, 72), (766, 88), (757, 97), (749, 101)], v=90).fold([(794, 58), (784, 70), (772, 82), (770, 88), (780, 80), (790, 68)], v=150)
_b = [[(-4, 19), (-14, 20), (-30, 28), (-43, 40), (-51, 49)], [(-8, 22), (-18, 29), (-25, 40), (-29, 51)], [(-52, 51), (-44, 50), (-36, 46.5)], [(-51, 54.5), (-41, 59), (-27, 60.5)],
      [(-48, 59), (-41, 64), (-33, 67)], [(-1.5, 70), (-7, 74.5), (-15, 75.5)], [(-3, 14.5), (-7, 12), (-12, 11)]]
BI.line(*_b, *[[(-x, p) for x, p in s] for s in _b], w=.75, taper=(.25, .5))
BI.line([(.2, 34), (0, 50), (.2, 66), (-.4, 82)], w=1.3, taper=(.6, .15))
BI.fold([(0, 40), (2, 60), (1.5, 82), (-3.5, 82), (-2, 60)], v=130)
for _s in (FI, SI, BI):
    _s.done()


def cap_paint(q):
    f, b = sm(.42, .62, -q.ny), sm(.42, .62, q.ny)
    f = f * (q.y < 768)
    s = np.clip(1 - f - b, 0, 1)
    get = lambda k: FI(q.x, q.p, k) * f + SI(q.y, q.p, k) * s + BI(q.x, q.p, k) * b
    c = flat(q, BASE)
    # Fine strands that fan out from the ties
    dy, dp = q.y - rig.TIE[1], q.p - rig.TIE[2]
    a, d = np.arctan2(dp, dy), np.hypot(dy, dp)
    st = np.sin(a * 23 + 2 * np.sin(a * 5)) * sm(6, 14, d) * (1 - sm(40, 66, d))
    c = mix(c, SHADE, .3 * sm(.45, 1, st) * s)
    c = mix(c, SHADE * .97, get('shade') * .8)
    c = mix(c, SHADE * .95, .75 * np.exp(-(d / 9) ** 2))
    c = mix(c, np.ones(3), .7 * project(q.x, q.y, q.p, q.ny, (GF, GS, GB)) * (1 - s))
    c = mix(c, SHADE, sm(.9, 1, q.v) * .5)
    return mix(c, LINE, np.clip(get('ink') * .75, 0, 1))


def shell():
    """The inside of the bob, seen below the jaw and through the gaps between locks."""
    d = np.linspace(-1, 1, 145)
    a = PI + d * np.radians(91)
    teeth = np.abs(((d * 6.5 + .25) % 1) * 2 - 1) ** 1.3
    G = []
    for q in np.linspace(0, 1, 24):
        end = 154 + 10.5 * teeth - 5 * np.abs(d) ** 4
        P, _ = vol(a, 86 + (end - 86) * q, -8.5 - 4 * np.abs(d) ** 6 + 2.5 * sm(.8, 1, q))
        G.append(P)
    m = orient(grid(np.array(G)), (0, 763, 110))
    m = thicken(m, 1.6)
    m.N = normals(m)
    return m, np.array(G)


def shell_paint(q):
    c = mix(flat(q, UNDER), DEEP, .45 * sm(.3, .95, np.sin(np.arctan2(q.x, q.y - CX) * 26) ** 2))
    return mix(c, DEEP, (1 - sm(95, 140, q.p)) * .8)


def fringe():
    head_w = rig.only('Head')
    F = dict(by='x', n=30, k=9)
    flip = lambda E: [(-r[0] + .5 * np.sin(r[1] * .07), r[1] + .4, *r[2:]) for r in E]
    top = lambda E: [(E[0][0] * .1, 16.8, -3.4)] + [(x, p, float(-2.6 + 4.2 * sm(19, 31, p) - 4.6 * sm(74, 100, p))) for x, p in E]      # tucked under the parting
    out = []
    # Locks overlap in the upper half and only part near their tips
    t1 = ([(-9, 21), (-22, 34), (-31, 50), (-35.5, 66), (-37.6, 82), (-36.8, 92), (-33.4, 98.4)], [(-5, 21), (-13, 36), (-20, 51), (-26, 66), (-29.6, 78), (-31.4, 90), (-33.1, 98.6)])
    t2 = ([(-7, 21), (-18, 36), (-26, 51), (-28.8, 66), (-29.2, 79), (-28.6, 90), (-25.4, 97.3)], [(-3, 21), (-8, 37), (-13, 52), (-18, 67), (-21.4, 79), (-23.5, 90), (-25.1, 97.5)])
    t3 = ([(-5, 21), (-14.5, 36), (-20.4, 51), (-21.8, 67), (-21, 79), (-20, 90), (-17.2, 96.9)], [(-2, 21), (-5, 37), (-8, 50), (-11.6, 65), (-14.6, 79), (-16, 90), (-16.9, 97)])
    for (A, B), o in ((t1, -.9), (t2, -1.3), (t3, -.8)):
        out.append(lock_vol(top(A), top(B), lift=o, t=1.3, own=.25, **F))
        out.append(lock_vol(top(flip(A)), top(flip(B)), lift=o, t=1.3, own=.25, **F))
    t0 = ([(9, 22), (24, 33), (34, 48), (40, 64), (43.4, 80), (43.6, 91), (40.4, 97.6)], [(6, 22), (15, 36), (22, 51), (26.6, 66), (31, 80), (35, 91), (40, 97.8)])
    out.append(lock_vol(top(t0[0]), top(t0[1]), lift=-1.6, t=1.3, own=.25, **F))
    c1 = ([(-4, 20.5), (-11, 34), (-15.4, 48), (-17, 62), (-16.7, 76), (-14.8, 88), (-10.8, 95.6), (-5.2, 99.6)], [(-.5, 20.5), (-.2, 36), (0, 50), (-.4, 64), (-2, 78), (-4.6, 89), (-5.2, 95.5), (-4.9, 99.8)])
    c3 = ([(.5, 20.5), (2, 36), (3, 50), (3.6, 64), (5.4, 78), (8.4, 89), (11, 95.6), (13.3, 99.6)], [(4, 20.5), (11, 33), (15.2, 47), (17, 62), (17.8, 76), (17.8, 88), (16.4, 95), (13.6, 99.8)])
    st = ([(-1, 43), (-3.4, 53), (-3.6, 64), (-2.2, 76), (.8, 88), (4.4, 97.5)], [(-.2, 43), (-.3, 55), (-.1, 66), (1.9, 77), (4.8, 88), (7.4, 97.5)], hexc('bfa3e6'))
    c2 = ([(-2, 20), (-6, 36), (-8, 50), (-8.6, 64), (-7.4, 78), (-5.4, 90), (-2.6, 98.5)], [(2, 20), (7, 36), (10, 50), (11, 64), (10.6, 78), (9.4, 90), (7, 98.7)])
    for (A, B), o, kw in ((c1, -.4, {}), (c3, -.4, {}), (c2, 0, dict(streak=st))):
        out.append(lock_vol(top(A), top(B), lift=o, t=1.4, own=.25, **F, **kw))
    for L in out:
        L.weight(head_w)
    # Her right: a shorter lock that sweeps in over the cheek, with a thin one behind it
    a = lock_vol([(-.4, 14.6, -3.4), (-4, 13.6, -1), (-9.5, 14.2, .6), (-16.5, 17, 1.4), (-25.5, 23.2, 1), (-33.5, 32), (-40.3, 43), (-45, 55), (-48, 68), (-49.6, 82), (-49.6, 95), (-47.8, 107), (-43.4, 117), (-35.4, 123.3, -1), (-27.2, 125, -1)],
                 [(-.3, 15.4, -3.4), (-3.4, 16.8, -1.6), (-7.5, 19, -.2), (-12.5, 21.4, .4), (-18.5, 27, .3), (-23.8, 35), (-28.8, 45.4), (-32.6, 57), (-35.5, 70), (-37.2, 82), (-37.7, 92), (-37.2, 103), (-35.2, 113), (-31.6, 120.4, -1), (-26.8, 125.3, -1)],
                 40, 13, by='x', lift=np.interp(np.arange(40), [0, 5, 14], [0, .7, 2.4]), t=2, own=.35)
    b = lock_xyz([(-48, 746, 80), (-50.4, 746, 97), (-49.6, 743, 110), (-46.3, 736.5, 124), (-41.4, 728.6, 137), (-35.4, 721.6, 147), (-31, 719, 151)],
                 [(-44, 735, 80), (-46, 734, 97), (-44.6, 731, 110), (-40.6, 725.5, 124), (-36, 721, 137), (-32.6, 718.8, 146), (-30.8, 718.8, 151.2)], k=7, t=1.3, tip=(130, 158), amt=.7, own=.35)
    # Her left: the long lock with a purple tip
    e1 = [(.3, 737.4, 17.8), (3.4, 731.6, 17.4), (8, 726.4, 18.8), (17, 719.6, 23), (24.4, 716, 30), (30.4, 713.8, 41), (35.2, 714, 53), (38.4, 716.6, 66), (40.2, 719.6, 80), (40.7, 722, 92), (40.7, 724, 105), (39.8, 725, 120),
          (37.8, 725, 135), (34.8, 723.6, 150), (32.4, 723, 163), (32, 726, 172), (33, 733.4, 178)]
    e2 = [(.4, 738, 17.2), (4.4, 737, 13.8), (11.4, 738, 13.6), (20.5, 740, 17.4), (30, 743, 24.6), (38, 746.6, 34.2), (44, 749.5, 45), (48.2, 751.5, 57), (50.8, 752, 70), (52, 751, 83), (52.2, 749.4, 95), (50.6, 745, 108), (47.6, 739.6, 120),
          (44, 735.2, 132), (39.8, 731.8, 145), (36.8, 729.4, 155), (34.8, 729, 165), (34.4, 731, 172), (33.2, 733.8, 178.3)]
    st = ([(41.6, 112), (39.5, 125), (36, 140), (33.4, 152)], [(42.2, 112), (41.4, 125), (38.4, 140), (34.4, 152)], hexc('b9a4dd'))
    c = lock_xyz(e1, e2, 46, 13, belly=3.2, lift=np.interp(np.arange(46), [0, 5, 14], [-1.2, -.4, .8]), t=1.8, tip=(138, 164), amt=.95, streak=st, own=.4)
    return out + [a.weight(side_w('Right')), b.weight(side_w('Right')), c.weight(side_w('Left'))]


def bob():
    """Broad upper locks, a purple under-layer that flicks out, and loose wisps."""
    out = []
    add = lambda L: out.append(L.weight(bob_w))
    ends = dict(tip=(141, 159), amt=.85, own=.35)
    side = [  # row at the top, angles at the top / middle, tip angle, tip row, lift
        (82, 97, 115, 98, 115, 87, 154.8, .5), (63, 104, 128, 106, 126, 99.5, 151.8, -.4), (53, 113, 138, 118, 140, 113, 152.4, .1)]
    back = [(62, 129, 154, 133, 155, 160.5, 152.8, -.5), (74, 146, 166, 149, 166, 168.5, 153.2, 0), (78, 157, 181, 160, 181, 178.5, 153.4, -.5)]
    for s in (1, -1):
        sg = lambda E: [(a * s, *r) for a, *r in E]
        for i, (p0, a0, b0, a1, b1, tp, pt, o) in enumerate(side):          # these curl forward
            pt += .7 * np.sin(5 * i + 2 * s)
            add(lock_vol(sg([(a0, p0, -7), (a0 * .6 + a1 * .4, p0 + 7, -3), (a1 - .6, p0 + 18, -.7), (a1, 109, 0), (a1 - .6, 123, 0), (a1 - 3, 136, 0), (tp + 2.6, 148, .2), (tp, pt, 2.2)]),
                         sg([(b0, p0, -7), (b0 * .6 + b1 * .4, p0 + 7, -3), (b1, p0 + 18, -.7), (b1, 109, 0), (b1 - 1.5, 123, 0), (b1 - 6, 136, 0), (b1 - 15, 147, .2), (tp + .5, pt + .4, 2.2)]), 30, 11, lift=o, t=2, **ends))
        for i, (p0, a0, b0, a1, b1, tp, pt, o) in enumerate(back):          # these sweep in to the centre
            pt += .7 * np.sin(3 * i + s)
            add(lock_vol(sg([(a0, p0, -7), (a0 * .6 + a1 * .4, p0 + 7, -3), (a1 - .6, p0 + 18, -.7), (a1, 107, 0), (a1 + 1.8, 123, 0), (a1 + 6.5, 137, 0), (a1 + 14, 147.5, 0), (tp, pt, .8)]),
                         sg([(b0, p0, -7), (b0 * .6 + b1 * .4, p0 + 7, -3), (b1, p0 + 18, -.7), (b1, 107, 0), (b1 + .4, 123, 0), (b1 + 1.2, 137, 0), (b1 + 2, 146, 0), (tp + .3, pt + .4, .8)]), 30, 11, lift=o, t=2, **ends))
        # The front end of the bob, seen beside the cheek
        add(lock_xyz([(52 * s, 790, 58), (51 * s, 789, 76), (51 * s, 788, 100), (51 * s, 786, 116), (49.6 * s, 782, 132), (48.6 * s, 772, 144), (51.6 * s, 765, 152), (57.4 * s, 760.6, 155.4)],
                     [(58.6 * s, 794, 56), (62 * s, 788, 76), (65.4 * s, 782.6, 100), (66 * s, 781, 116), (63.6 * s, 778, 132), (59 * s, 770, 143), (56.6 * s, 764.6, 150), (57.4 * s, 760.4, 155)], 30, 9, belly=2, axis=(58 * s, 860), lift=0, t=1.6, traced=False, lines=2, **ends))
    # The lock over the centre comes to a point
    add(lock_vol([(-176, 78, -7), (-176.2, 85, -3), (-176.5, 96, -.4), (-178.8, 112, .8), (-182.6, 128, .8), (-184.2, 140, .8), (-183.4, 147, 1)],
                 [(-198, 78, -7), (-197.8, 85, -3), (-197.5, 96, -.4), (-195.6, 112, .8), (-191, 128, .8), (-186.5, 140, .8), (-183.7, 147.5, 1)], 26, 11, lift=.2, t=2, tip=(143, 162), amt=.5, own=.35))
    under = dict(base=TIP, shade=UNDER, tip=(150, 168), tipcol=hexc('d2bfea'), ink=hexc('7d6aa0'), root=DEEP, dark=.8, shine=False, own=.5, soft=.6, traced=False, rim=0)
    claws = [(106, 163.5, 8), (121, 168, 9), (137, 166.4, 9), (152, 169.4, 8), (166, 168, 6), (179, 169.6, 0)]
    for s in (1, -1):
        sg = lambda E: [(a * s, *r) for a, *r in E]
        for i, (c, pt, fl) in enumerate(claws):
            A = [(c - 9.5, 118, -5), (c - 9.5, 134, -4.4), (c - 9.2, 147, -4), (c - 8.6, pt - 10, -3), (c - 8.6, pt - 4.5, -1.6), (c - 4.6 - fl, pt, 1)]
            B = [(c + 9.5, 118, -5), (c + 9.5, 134, -4.4), (c + 9.2, 146, -4), (c + 7.4, pt - 12, -3), (c + 2.6, pt - 4.5, -1.6), (c - 4.2 - fl, pt + .4, 1)]
            add(lock_vol(sg(A), sg(B), 24, 9, lift=.9 * (i % 2), t=2, **under))
        # A loose wisp outside each side of the bob
        fly = dict(t=1.7, under=1.7, wrap=True, tip=(128, 152), amt=.55, shine=False, own=.5, traced=False)
        add(lock_xyz([(58 * s, 797, 58), (63 * s, 797, 76), (70.6 * s, 796, 97), (76.2 * s, 795, 110), (78.6 * s, 793, 122), (77 * s, 790, 133), (72.6 * s, 786, 141), (63.6 * s, 780, 145.2)],
                     [(56 * s, 790, 58), (60 * s, 790, 76), (65.8 * s, 789, 97), (70.4 * s, 788, 110), (73.2 * s, 787, 122), (73 * s, 785.6, 133), (69.6 * s, 783, 140.4), (63.2 * s, 779.6, 144.8)], 32, 7, axis=(40 * s, 900), **fly))
    return out


def tails():
    """Locks of the bunch on her left; the other side is mirrored."""
    def bunch(path, w, ref=(-.42, -.85, .3), flat_=.8, **kw):
        path = spline(path, 34)
        s = np.linspace(0, 1, 34)
        r = np.interp(s, *zip(*w))
        T, S, N = frames(path, ref)
        u = np.linspace(-1, 1, 9)[None, :, None]
        G = path[:, None] + S[:, None] * u * r[:, None, None]
        Nn = np.broadcast_to(N[:, None], G.shape)
        t = r.max() * flat_
        L = Lock(G, Nn, t=t, under=t, wrap=True, own=.85, shine=False, traced=False, **kw)
        return L.weight(tail_w)
    end = dict(tip=(78, 96), jag=.45, rim=.5, tipcol=hexc('c9b2ea'))
    main = bunch([(60, 798.6, 50.5), (67.5, 804.6, 54), (75.4, 812.4, 62.5), (81.6, 818, 74), (84.6, 821.6, 85), (84, 821, 94.6), (80, 816.6, 102.6), (72.6, 808, 106)],
                 [(0, 3.6), (.12, 5.2), (.4, 6.7), (.7, 6.6), (.88, 4), (1, .15)], lines=2, **end)
    outer = bunch([(60.6, 800, 48), (69, 808, 49.5), (79.5, 819, 58), (88, 827, 69.5), (93.4, 831.6, 81), (94.6, 832.6, 91), (91, 829, 101)], [(0, 2), (.2, 3.4), (.6, 3), (.85, 2), (1, .15)], lines=1)
    top = bunch([(60.6, 801, 46.8), (68, 806, 44.6), (76, 814, 48.4), (81, 820, 57), (83.4, 823, 66)], [(0, 2), (.3, 3.2), (.7, 2.4), (1, .15)], lines=1)
    return [main, outer, top]


def ties():
    ax = np.array([.86, .5, .06])
    ax /= np.linalg.norm(ax)
    e1 = np.cross(ax, [0, 0, 1.]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(ax, e1)
    a = np.linspace(0, 2 * PI, 41)[:-1]
    c = rig.TIE + ax * -3.2
    ring = c + 6.9 * (np.cos(a)[:, None] * e1 + 1.05 * np.sin(a)[:, None] * e2)
    m = torus(ring, 2.6 + .3 * np.cos(3 * a), 12)
    knot = tube(spline([(58.6, 795.6, 44.4), (61.6, 798, 42.4), (65, 801, 41.8), (68, 803.6, 43)], 10), (0, 0, -1), np.interp(np.arange(10), [0, 1, 4, 8, 9], [1.2, 2, 2.5, 2.3, 1.4]), np.interp(np.arange(10), [0, 1, 4, 8, 9], [1.2, 1.9, 2.3, 2.1, 1.3]), 12)
    return both(join([m, knot]).weight(rig.only('Head')))


def tie_paint(q):
    c = mix(flat(q, hexc('cbbbe0')), hexc('ede6f5'), sm(.52, .75, .5 + .5 * np.sin(q.u * 26)) * .8)
    return mix(c, hexc('a48fc4'), sm(.66, .9, .5 + .5 * np.sin(q.u * 26 + 2.4)) * .7)


def build():
    """[(name, mesh, texture)]"""
    locks = fringe() + bob()
    t = tails()
    mir = []
    for L in t:
        M = object.__new__(Lock)
        M.__dict__.update(L.__dict__)
        M.mesh, M.outer, M.volN, M.N = L.mesh.mirror(), L.outer * [-1, 1, 1], L.volN * [-1, 1, 1], L.N * [-1, 1, 1]
        mir.append(M)
    hair, tex = atlas(locks + t + mir)
    c, G = cap()
    sh, S = shell()
    c.weight(rig.only('Head'))
    sh.weight(bob_w)
    return [('Hair', hair, tex), ('HairTop', c, bake(G, cap_paint, 2048, 768, True)), ('HairUnder', sh, bake(S, shell_paint, 512, 128, False)), ('HairTies', ties(), None)]
