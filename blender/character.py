"""The character itself: every body part, its texture and its skin weights."""
import numpy as np
from geo import *

PI = np.pi
C = {k: hexc(v) for k, v in dict(
    purple='cdbbe8', purple2='b7a3da', deep='a48fcd', light='f1eaf8', line='8f7fb5',
    skin='fde9e2', skin2='f4cfc8', hair='f1e6e2', hair2='d9c8ca', tip='b79fe6',
    shirt='f7f3fb', shirt2='dcd3ea', white='f6f1fa', metal='d9d6e4', dark='4a3a5c').items()}


# ---------------------------------------------------------------- weights
def torso(V):
    """Vertical chain Hips > Spine > Chest > UpperChest > Neck > Head."""
    p = V[:, 2]
    names = ['Hips', 'Spine', 'Chest', 'UpperChest', 'Neck', 'Head']
    cuts = [(450, 22), (380, 25), (300, 30), (188, 9), (156, 6)]
    up = [np.ones(len(p))] + [1 - sm(c - w, c + w, p) for c, w in cuts] + [np.zeros(len(p))]
    return {n: up[i] - up[i + 1] for i, n in enumerate(names)}


SHO, ELB, WRI = np.array([[60, 765, 222], [133, 765, 328], [212, 766, 449.]])
ARM = (WRI - SHO) / np.linalg.norm(WRI - SHO)
OUT = np.array([-ARM[2], 0, ARM[0]]) * -1          # perpendicular: up and outwards
if OUT[0] < 0:
    OUT = -OUT
T_ELB, T_WRI = (ELB - SHO) @ ARM, (WRI - SHO) @ ARM


def blend(a, b, t):
    return {k: a.get(k, 0) * (1 - t) + b.get(k, 0) * t for k in set(a) | set(b)}


def arm(V):
    t = (V - SHO) @ ARM
    e = sm(T_ELB - 22, T_ELB + 22, t)
    h = sm(T_WRI - 4, T_WRI + 8, t)
    limb = {'LeftUpperArm': 1 - e, 'LeftLowerArm': e * (1 - h), 'LeftHand': e * h}
    body = blend(torso(V), {'LeftShoulder': np.ones(len(V))}, 0.45)
    return blend(body, limb, sm(-22, 34, t))


def jacket_w(V):
    w = torso(V)
    x = np.abs(V[:, 0])
    k = sm(48, 92, x) * (1 - sm(235, 320, V[:, 2])) * 0.75
    for side, m in (('Left', V[:, 0] > 0), ('Right', V[:, 0] <= 0)):
        w = blend(w, {side + 'UpperArm': np.full(len(V), .55), side + 'Shoulder': np.full(len(V), .45)}, k * m)
    return w


def leg(V):
    p, y = V[:, 2], V[:, 1]
    h, k, a = sm(462, 535, p), sm(632, 678, p), sm(905, 935, p)
    toe = a * (1 - sm(684, 704, y))
    return {'Hips': 1 - h, 'LeftUpperLeg': h * (1 - k), 'LeftLowerLeg': h * k * (1 - a),
            'LeftFoot': h * k * (a - toe), 'LeftToes': h * k * toe}


def only(name):
    return lambda V: {name: np.ones(len(V))}


# ---------------------------------------------------------------- head
FACE = np.array([  # row, half width, front, back, y of widest point, exponent
    [13, 6, 748, 776, 762, 2.0], [16, 17, 738, 790, 762, 2.0], [22, 29, 724, 808, 763, 2.1],
    [35, 41, 709, 826, 764, 2.2], [50, 47, 701, 836, 765, 2.25], [70, 49.5, 698, 840, 765, 2.3],
    [85, 49.5, 698, 839, 765, 2.35], [98, 48.5, 700, 835, 765, 2.35], [108, 47.5, 702, 829, 764, 2.35],
    [118, 45.5, 702, 821, 762, 2.3], [128, 41.5, 702, 810, 760, 2.2], [136, 36, 703, 798, 757, 2.1],
    [143, 29, 704.5, 785, 752, 2.0], [149, 21.5, 706, 770, 746, 2.0], [154, 14, 708.5, 754, 738, 2.0],
    [157.5, 7, 713, 742, 730, 2.0], [158.5, 2, 720, 734, 727, 2.0]])
_face = curve(FACE[:, 0], FACE[:, 1:])


def head_grid(nr=110, nc=120):
    p = np.linspace(13, 158.5, nr)
    a = np.arange(nc) * 2 * PI / nc
    G = np.zeros((nr, nc, 3))
    for i, q in enumerate(p):
        hw, yf, yb, cy, n = _face(q)
        x, y = superring(0, hw, yf, yb, cy, n, a)
        f = (np.cos(a) > 0)
        nose = 7.6 * np.exp(-(x / 3.8) ** 2) * np.exp(-((q - 121) / (9 if q < 121 else 3.2)) ** 2)
        lips = 1.6 * np.exp(-(x / 7) ** 2) * (np.exp(-((q - 135) / 2.6) ** 2) + np.exp(-((q - 141.5) / 2.4) ** 2))
        sock = 1.8 * np.exp(-((np.abs(x) - 22) / 12) ** 2) * np.exp(-((q - 104) / 10) ** 2)
        G[i] = np.stack([x, y + (sock - nose - lips) * f, np.full(nc, q)], 1)
    return G


HEAD = head_grid(160, 240)


def on_face(x, p, lift=0.0):
    """Project (x, row) onto the front of the head."""
    x, p = np.broadcast_arrays(np.asarray(x, float), np.asarray(p, float))
    out = np.zeros(x.shape + (3,))
    rows = HEAD[:, 0, 2]
    front = np.r_[np.arange(180, 240), np.arange(0, 61)]
    for i in np.ndindex(x.shape):
        r = np.clip(np.searchsorted(rows, p[i]) - 1, 0, len(rows) - 2)
        f = (p[i] - rows[r]) / (rows[r + 1] - rows[r])
        L = HEAD[r, front] * (1 - f) + HEAD[r + 1, front] * f
        out[i] = x[i], np.interp(x[i], L[:, 0], L[:, 1]) - lift, p[i]
    return out


def face_paint(x, y, p, u, v):
    c = np.broadcast_to(C['skin'], x.shape + (3,)).copy()
    f = y < 750
    ax = np.abs(x)
    blush = np.exp(-((ax - 32) / 10) ** 2 - ((p - 122) / 5.5) ** 2) * .5
    c = mix(c, hexc('f9b7b5'), blush * f)
    c = mix(c, hexc('f0b4ae'), .75 * np.exp(-(x / 1.5) ** 2 - ((p - 125) / 1.0) ** 2) * f)
    c = mix(c, C['skin2'], sm(151, 157, p) * .8)
    b = 83.5 - 2.6 * np.sin(np.clip((ax - 12) / 27, 0, 1) * PI * .8) + .06 * (ax - 12)
    c = mix(c, hexc('9d8592'), band(ax, 13, 38, 1) * band(p, b - .75, b + .75, .4) * f)
    lid = 92.6 + ((ax - 24) / 13) ** 2 * 2.2
    c = mix(c, hexc('c9958f'), band(ax, 15, 36, 2) * band(p, lid - .4, lid + .4, .35) * .8 * f)
    return c


EYE_X = 24.0


def eye_curves(s):
    """Upper / lower lid rows for s in -1 (nose side) .. 1 (temple side)."""
    top = 95.6 + 7.0 * np.abs(s) ** 2.4 + 1.2 * (s < 0) * s ** 2
    bot = 117.6 - 8.5 * np.abs(s) ** 2.6 - 1.5 * (s > 0) * s ** 2
    return top, bot


def eye_xs(s):
    return EYE_X + 13.2 * s + .6


def eye_paint(x, y, p, u, v):
    s = (x - EYE_X - .6) / 13.2
    top, _ = eye_curves(s)
    c = np.broadcast_to(hexc('fdfbff'), x.shape + (3,)).copy()
    c = mix(c, hexc('c9bfe0'), 1 - sm(2.0, 5.5, p - top))
    dx, dy = (x - EYE_X) / 8.0, (p - 106.2) / 10.6
    r = np.sqrt(dx ** 2 + dy ** 2)
    g = np.clip((dy + 1) / 2, 0, 1)
    iris = mix(np.broadcast_to(hexc('5b3f95'), c.shape), hexc('9a74d2'), sm(.15, .6, g))
    iris = mix(iris, hexc('dcb9f7'), sm(.58, .98, g))
    iris = mix(iris, hexc('4a3180'), sm(.84, .95, r) * .85)
    iris = mix(iris, hexc('3a2468'), 1 - sm(.30, .38, np.sqrt((dx * 1.25) ** 2 + ((dy + .05) * .95) ** 2)))
    glow = np.sqrt((dx / .62) ** 2 + ((dy - .55) / .24) ** 2)
    iris = mix(iris, hexc('efd6ff'), (1 - sm(.6, 1.1, glow)) * .75)
    c = mix(c, iris, 1 - sm(.96, 1.03, r))
    # Highlights sit up and to the same side in both eyes, so mirror() is undone in build
    h1 = np.sqrt(((x - EYE_X + 2.6) / 2.5) ** 2 + ((p - 101.4) / 3.0) ** 2)
    h2 = np.sqrt(((x - EYE_X - 3.6) / 1.3) ** 2 + ((p - 111.6) / 1.5) ** 2)
    return mix(c, np.ones(3), np.maximum(1 - sm(.85, 1.1, h1), 1 - sm(.8, 1.15, h2)))


def eye_parts():
    s = np.linspace(-1, 1, 25)
    t = np.linspace(0, 1, 13)[:, None]
    top, bot = eye_curves(s)
    X = eye_xs(s)
    shut = bot - 3.2 + 1.0 * (1 - s ** 2)                  # where the lids meet
    G = on_face(np.broadcast_to(X, (13, 25)), top + (bot - top) * t, .5)
    K = on_face(np.broadcast_to(X, (13, 25)), shut + (bot - 1.2 - shut) * t * .25, .15)
    eye = orient(grid(G), (24, 760, 106))
    eye.keys['Blink'] = K.reshape(-1, 3)
    # Upper lash: a tapered band that follows the lid, with a wing at the temple side
    s = np.linspace(-1.06, 1.2, 34)
    X = eye_xs(s)
    top, bot = eye_curves(np.clip(s, -1, 1))
    top = top + 2.0 * np.clip(s - 1, 0, 1) * 6
    th = 3.5 * np.clip(1 - np.abs((s - .15) / 1.08) ** 3.2, .06, 1) + 1.0 * np.exp(-((s - .85) / .2) ** 2)
    shut = (bot - 3.2 + 1.0 * (1 - np.clip(s, -1, 1) ** 2))
    k = np.array([-1, -.5, 0, .3])[:, None]
    lift = np.array([.5, 1.3, 1.5, .8])[:, None]
    L = on_face(np.broadcast_to(X, (4, 34)), top + th * k) - np.stack([0 * lift, lift, 0 * lift], -1)
    LK = on_face(np.broadcast_to(X, (4, 34)), shut + th * .75 * k) - np.stack([0 * lift, lift, 0 * lift], -1)
    lash = orient(grid(L), (24, 760, 106))
    lash.keys['Blink'] = LK.reshape(-1, 3)
    parts = [lash]
    # Lash tips
    for s0, dx, dy in ((1.02, 4.2, -1.6),):
        x0 = eye_xs(s0)
        t0, b0 = eye_curves(min(s0, 1))
        tri = lambda q: np.stack([on_face([x0 - 2.2, x0 + .2], [q - 1.2, q + 1.0], 1.2),
                                  on_face([x0 + dx, x0 + dx + .3], [q + dy, q + dy + .3], 1.0)])
        m = orient(grid(tri(t0 - .6)), (24, 760, 106))
        m.keys['Blink'] = tri(b0 - 3.4).reshape(-1, 3)
        parts.append(m)
    # Thin lower lash line
    s = np.linspace(.15, 1.0, 14)
    _, b = eye_curves(s)
    k = np.array([-.35, .55])[:, None]
    low = orient(grid(on_face(np.broadcast_to(eye_xs(s), (2, 14)), b + k, .8)), (24, 760, 106))
    low.keys['Blink'] = on_face(np.broadcast_to(eye_xs(s), (2, 14)), b - 1.2 + k, .3).reshape(-1, 3)
    parts.append(low)
    return eye, join(parts), G


def mouth():
    s = np.linspace(-1, 1, 21)
    k = np.linspace(0, 1, 7)[:, None]

    def shape(w, bow, op, line=.95):
        mid = 138.4 - bow * (np.abs(s) ** 2)
        taper = np.sqrt(np.clip(1 - s ** 2, 0, 1))
        h = line * (.35 + .65 * taper) + op * taper
        return on_face(np.broadcast_to(s * w, (7, 21)), mid - .4 + h * k, .45)
    m = orient(grid(shape(6.4, .9, 0)), (0, 760, 138))
    m.keys['Smile'] = shape(9.0, 3.0, .3).reshape(-1, 3)
    m.keys['MouthOpen'] = shape(6.0, .6, 7.5).reshape(-1, 3)
    return m


def ear():
    a = np.linspace(0, 2 * PI, 28, endpoint=False)
    rows = []
    for d, r in ((-3, .62), (0, .9), (3.2, 1.0), (4.8, .93), (4.2, .74), (1.6, .5), (1.0, .2)):
        w = 8.2 * (1 - .28 * np.sin(-a) * -1)           # narrower towards the lobe
        rows.append(np.stack([49 + d + 2.2 * np.cos(a) * r, 768 + w * r * np.cos(a) - 1.5 * r * np.sin(a),
                              112 + 15 * r * np.sin(a)], 1))
    return orient(grid(np.array(rows), True, True, True), (45, 768, 112))


def ear_inner():
    a = np.linspace(0, 2 * PI, 24, endpoint=False)
    rows = [np.stack([49 + 2.6 + 1.4 * k + 1.4 * np.cos(a) * r, 768.4 + 8.2 * r * np.cos(a) - 1.5 * r * np.sin(a),
                      110.5 + 15 * r * np.sin(a)], 1) for k, r in ((0, .62), (1, .56), (1.3, .2))]
    return orient(grid(np.array(rows), True, False, True), (40, 768, 112))


# ---------------------------------------------------------------- hair
HT = np.array([  # row, half width, front, back
    [6.5, 1, 746, 762], [8, 12, 734, 773], [13, 27, 715, 791], [22, 40, 700, 809], [35, 50, 690, 825],
    [50, 56, 685, 834], [70, 59, 683, 842], [90, 61, 683.5, 847], [110, 63, 686, 848], [130, 65, 691, 845],
    [150, 64, 698, 836], [165, 59, 706, 826], [185, 54, 716, 818]])
_ht = curve(HT[:, 0], HT[:, 1:])


def H(phi, p, off=0.0):
    """Point on the hair volume. phi: 0 front, 90 = +x side, 180 back (degrees)."""
    phi, p, off = np.broadcast_arrays(np.asarray(phi, float), np.asarray(p, float), np.asarray(off, float))
    q = _ht(p)
    a = np.radians(phi)
    x, y = superring(0, q[..., 0] + off, q[..., 1] - off, q[..., 2] + off, 763, 2.12, a)
    return np.stack([x, y, p], -1)


HC = np.array([0, 765, 80.0])


def lock(path, w, t=3.0, tip=(128, 168), dye=None, n=20, prof=None, k=10, ref=None):
    """Tapered strand. UV.v carries the dye amount, so every strand shares one ramp."""
    P = spline(path, n)
    s = np.linspace(0, 1, n)
    prof = prof or (lambda s: np.clip(.55 + 1.3 * s, 0, 1) * np.clip((1 - s) / .42, 0, 1) ** .75)
    r = np.maximum(prof(s), .02)
    out = P - HC if ref is None else np.broadcast_to(np.asarray(ref, float), P.shape)
    a = np.arange(k) * 2 * PI / k
    m = tube(P, out, w * r, t * np.maximum(r, .05) ** .7, k)
    d = sm(tip[0], tip[1], P[:, 2]) if dye is None else np.broadcast_to(dye(s) if callable(dye) else dye, n)
    vv = np.repeat(d, k)
    vv = np.r_[vv, d[0], d[-1]]
    uc = np.r_[np.tile(np.arange(k) / k, n), 0, 0]
    # Mirror u so the ramp has no seam
    uu = np.abs(((uc + .5) % 1) - .5) * 2
    m.UV = [[(np.clip(uu[i], .01, .99), 1 - np.clip(vv[i], .01, .99)) for i in f] for f in m.F]
    return m


def hair_ramp(x, y, p, u, v):
    c = np.broadcast_to(C['hair'], u.shape + (3,)).copy()
    c = mix(c, hexc('d8c6ee'), sm(.0, .5, v))
    c = mix(c, C['tip'], sm(.4, 1, v))
    dark = mix(np.broadcast_to(C['hair2'], c.shape), hexc('9a83cf'), sm(.1, .8, v))
    return mix(c, dark, sm(.42, .75, u) * .85)


TIE = np.array([60.0, 799, 50])


def cap_paint(x, y, p, u, v):
    """Scalp hair: strands run from the crown at the front, towards the ties elsewhere."""
    c = np.broadcast_to(C['hair'], x.shape + (3,)).copy()
    ang = np.arctan2(p - TIE[2], y - TIE[1])
    d = np.hypot(p - TIE[2], y - TIE[1])
    st = sum(np.sin(ang * f + o) for f, o in ((17, 0), (29, 1.3), (43, 4.0))) / 3
    c = mix(c, C['hair2'], sm(.0, .16, st - .36 - .34 * np.clip(d / 85, 0, 1)) * sm(6, 20, d) * .8)
    c = mix(c, C['hair2'], (1 - sm(.5, 1.6, np.abs(x))) * (y > 745) * .9)
    return mix(c, C['hair2'], sm(120, 150, p) * .7)


def hair_parts():
    # Closed under-shell so no scalp shows between strands
    ph = np.arange(0, 360, 4.0)
    f = np.abs((ph + 180) % 360 - 180)
    bottom = np.interp(f, [0, 40, 62, 75, 92, 108, 125, 180], [70, 74, 92, 90, 92, 125, 146, 150])
    r = np.linspace(0, 1, 40)[:, None] ** 1.15
    G = H(ph[None], 6.8 + (bottom[None] - 6.8) * r, -5 + 0 * r)
    under = orient(grid(G, True, True), HC)
    under.weight(only('Head'))
    # Swept-back top layer that is gathered into the ties
    ph = np.linspace(50, 310, 90)
    f = np.abs((ph + 180) % 360 - 180)
    bottom = np.interp(f, [50, 62, 78, 100, 112, 122, 135, 155, 180], [70, 84, 86, 72, 62, 58, 64, 75, 80])
    r = np.linspace(0, 1, 30)[:, None]
    off = 1.8 + .5 * np.sin(np.radians(ph * 13))[None] * r - 3.5 * sm(.9, 1, r)
    T = H(ph[None], 6.8 + (bottom[None] - 6.8) * r ** 1.1, off)
    top = orient(grid(T), HC)
    top.weight(only('Head'))

    rng = np.random.default_rng(7)
    locks = []

    def add(m, w):
        locks.append(m.weight(w))

    # Fringe: (end phi, end row, half width, dye)
    fringe = [(-50, 95, 9.5, 0), (-38, 98, 8.5, 0), (-27, 100, 10.5, 0), (-13, 96, 9, 0), (-3, 101, 9.5, 0),
              (10, 98, 8, 0), (20, 101, 10.5, 0), (34, 97, 9, 0), (46, 96, 9.5, 0)]
    for i, (e, q, w, d) in enumerate(fringe):
        lift = .6 + (i % 2) * 1.5
        pr = lambda s: np.clip(.35 + 1.5 * s, 0, 1) * np.clip((1.01 - s) / .34, 0, 1) ** .62
        pts = [H(e * .75, 9.5, -1), H(e * .9, 23, lift), H(e, 45, lift + .8), H(e, 70, lift + .6), H(e + (3.5 if e < 0 else -3.5), q, -3.0)]
        add(lock(pts, w, 2.8, dye=d, prof=pr), only('Head'))
    # The purple streak
    pts = [H(-3, 36, 2.2), H(-4, 55, 4.0), H(-2.5, 75, 4.2), H(2, 97, 1.5)]
    add(lock(pts, 2.6, 1.6, dye=.95, prof=lambda s: np.sin(np.clip(s, .03, .97) * PI) ** .6), only('Head'))

    def side(name):
        return lambda V: blend(only('Head')(V), only(name)(V), sm(85, 135, V[:, 2]))

    # Long face-framing strands
    for sgn, nm in ((1, 'LeftHairSide'), (-1, 'RightHairSide')):
        long = sgn > 0
        end = 176 if long else 150
        add(lock([H(sgn * 40, 10, -1), H(sgn * 53, 30, 2), H(sgn * 60, 60, 3), H(sgn * 61, 100, 1.5),
                  H(sgn * 57, 135, -4), H(sgn * (60 if long else 50), end, -9)], 9 if long else 8, 3, (118, 172), n=28,
                 prof=lambda s: np.clip(.4 + 2 * s, 0, 1) * np.clip((1 - s) / .5, 0, 1) ** .7), side(nm))
        add(lock([H(sgn * 50, 40, -1), H(sgn * 60, 65, 1), H(sgn * 66, 95, 0), H(sgn * 64, 122, -4),
                  H(sgn * 69, 143, -4)], 4.2, 2.4, (118, 165), n=24), side(nm))

    # Bob: two layers around the sides and back, tips flicking out
    def back(V):
        k = sm(75, 150, V[:, 2])
        ph = np.degrees(np.arctan2(V[:, 0], -(V[:, 1] - 763)))
        l, rr = sm(125, 165, ph) * -1 + 1, 1 - sm(125, 165, -ph)
        l, rr = l * (ph > 0), rr * (ph <= 0)
        w = {'LeftHairBack': k * l, 'RightHairBack': k * rr, 'HairBack': k * (1 - l - rr), 'Head': 1 - k}
        return w
    for layer in range(2):
        N = 14 if layer == 0 else 11
        for i, e in enumerate(np.linspace(-76 if layer else -80, 76 if layer else 80, N)):
            e = 180 + e + rng.uniform(-2, 2)
            q = (166 if layer == 0 else 153) + rng.uniform(-5, 4)
            bend = rng.choice([-1, 1]) * rng.uniform(4, 9)
            flick = rng.uniform(1, 8)
            o = -2.5 + 2.8 * layer + (i % 2) * .9
            pts = [H(e, 46, -8), H(e, 78, o - .5), H(e, 105, o + 1), H(e, 132, o + .5), H(e + bend * .35, q - 14, o - 2),
                   H(e + bend, q, o + flick - 4)]
            add(lock(pts, 15 + rng.uniform(-2, 2), 3.6, (122 + 6 * layer, 166), n=24,
                     prof=lambda s: np.clip(.7 + s, 0, 1) * np.clip((1 - s) / .36, 0, 1) ** .7), back)
    # Looped tails
    loops = []
    for j, (dy, spread, w) in enumerate(((0, 0, 8.5), (7, 3.5, 7.5), (-6, -3, 7))):
        pts = TIE + np.array([[0, 0, 0], [9, 5, -7], [21, 12, 0], [31 + spread, 17 + dy, 19], [33 + spread, 18 + dy, 38],
                              [27 + spread * .6, 13 + dy, 52 + spread], [17, 8 + dy, 57 - j * 2]])
        loops.append(lock(pts, w, 2.6, dye=lambda s: sm(.62, .98, s), n=26, ref=(.5, .75, -.25),
                          prof=lambda s: np.clip(.55 + 2 * s, 0, 1) * np.clip((1.0 - s) / .4, 0, 1) ** .7))
    pts = TIE + np.array([[0, 0, 0], [6, 4, 8], [8, 8, 30], [12, 12, 55], [8, 14, 88], [3, 10, 97]])
    loops.append(lock(pts, 4, 2.2, (118, 160), n=22, ref=(1, .4, 0)))
    tail = join(loops)

    def pony(V):
        d = np.linalg.norm(V - TIE, axis=1)
        a, b = sm(3, 16, d), sm(26, 44, d)
        return {'Head': 1 - a, 'LeftHairTail': a * (1 - b), 'LeftHairTailTip': a * b}
    tail.weight(pony)
    a = np.linspace(0, 2 * PI, 25)[:-1]
    n = np.array([.75, .45, -.2]); n /= np.linalg.norm(n)
    e1 = np.cross(n, [0, 0, 1]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    ringp = TIE + n * 3 + 6.6 * (np.cos(a)[:, None] * e1 * .85 + np.sin(a)[:, None] * e2)
    tie = torus(ringp, 3.4 * (1 + .12 * np.cos(a * 6))).weight(only('Head'))
    return under, G, top, T, join(locks + [tail, tail.mirror()]), join([tie, tie.mirror()])


def torus(ring, r, k=10):
    ring = np.asarray(ring, float)
    c = ring.mean(0)
    nx = np.roll(ring, -1, 0) - np.roll(ring, 1, 0)
    nx /= np.linalg.norm(nx, axis=1, keepdims=True)
    o = ring - c
    o -= (o * nx).sum(1, keepdims=True) * nx
    o /= np.linalg.norm(o, axis=1, keepdims=True)
    b = np.cross(nx, o)
    a = np.arange(k) * 2 * PI / k
    r = np.broadcast_to(r, len(ring))[:, None, None]
    P = ring[:, None] + r * (np.cos(a)[None, :, None] * o[:, None] + np.sin(a)[None, :, None] * b[:, None])
    P = np.concatenate([P, P[:1]])
    m = grid(P, True)
    # weld the seam row
    n0, C_ = len(ring), k
    m.F = [tuple(i - n0 * C_ if i >= n0 * C_ else i for i in f) for f in m.F]
    m.V = m.V[:n0 * C_]
    cc = np.repeat(ring, k, 0)
    if ((m.V - cc) * normals(m.V, m.F)).sum() < 0:
        m.F = [f[::-1] for f in m.F]; m.UV = [u[::-1] for u in m.UV]
    return m


# ---------------------------------------------------------------- body under the clothes
def neck():
    T = curve([146, 176, 184, 191, 200, 214], np.array([
        [16, 741, 777, 759], [16.5, 740, 778, 759], [20, 738, 781, 760], [31, 729, 786, 762], [44, 721, 790, 763], [48, 716, 792, 763]]))
    p = np.linspace(140, 214, 26)
    a = np.arange(40) * 2 * PI / 40
    G = np.array([np.stack([*superring(0, *T(q), 2.1, a), np.full(40, q)], 1) for q in p])
    return orient(grid(G, True))


def limb(rows, tab, cols=40, wob=None):
    T = curve(tab[:, 0], tab[:, 1:])
    a = np.arange(cols) * 2 * PI / cols
    G = np.zeros((len(rows), cols, 3))
    for i, q in enumerate(rows):
        cx, hw, yf, yb = T(q)
        d = 0 if wob is None else wob(q, a)
        x, y = superring(cx, hw + d, yf - d, yb + d, (yf + yb) / 2, 2.05, a)
        G[i] = np.stack([x, y, np.full(cols, q)], 1)
    return G


def legs():
    t = np.array([[495, 47, 37, 704, 792], [530, 48, 36.5, 705, 791], [580, 50, 33.5, 711, 787], [620, 53, 29.5, 718, 783],
                  [645, 55, 26.8, 723, 781], [660, 56, 26.2, 725, 782], [685, 59, 26.4, 731, 787], [715, 64, 26, 737, 793],
                  [750, 69, 24.2, 742, 794], [800, 71, 20, 750, 792]])
    G = limb(np.linspace(495, 800, 60), t)
    q = G[..., 2]
    G[..., 1] -= 2.2 * np.exp(-((q - 652) / 11) ** 2 - ((G[..., 0] - 55) / 12) ** 2) * (G[..., 1] < 752)
    return orient(grid(G, True)).weight(leg), G


def leg_paint(x, y, p, u, v):
    c = np.broadcast_to(C['skin'], x.shape + (3,)).copy()
    f = y < 750
    c = mix(c, C['skin2'], .55 * np.exp(-((x - 55) / 11) ** 2 - ((p - 662) / 4) ** 2) * f)
    return mix(c, C['skin2'], (1 - sm(528, 545, p)) * .7)


# ---------------------------------------------------------------- clothes
def shirt():
    t = curve([0, .06, .16, .32, .55, 1], np.array([
        [30, 717, 786, 762], [43, 710, 792, 762], [55, 706, 796, 763], [62, 701, 798, 764], [72, 697, 802, 764], [86, 691, 806, 764]]))
    cols = 72
    a = np.arange(cols) * 2 * PI / cols
    k = np.linspace(0, 1, 50)
    top = 183 + 17 * np.maximum(np.cos(a), 0) ** 1.5
    G = np.zeros((50, cols, 3))
    for i, s in enumerate(k):
        x, y = superring(0, *t(s), 2.3, a)
        q = top + (463 - top) * s
        f = np.cos(a) > 0
        y = y - f * sm(.3, .8, s) * (1.5 + 1.6 * np.sin(x * .16 + q * .045) + 1.1 * np.sin(x * .1 - q * .07))
        G[i] = np.stack([x, y, q], 1)
    m = orient(grid(G, True))
    return thicken(m, 1.6).weight(torso), G


def tri(x, p, ax, ap, bx, bp, w):
    """Soft tapered fold mark from A to B."""
    dx, dy = bx - ax, bp - ap
    L = np.hypot(dx, dy)
    t = ((x - ax) * dx + (p - ap) * dy) / L ** 2
    d = ((x - ax) * dy - (p - ap) * dx) / L
    ww = w * np.sin(np.clip(t, 0, 1) * PI) ** .8
    return sm(-.6, .6, ww - np.abs(d)) * (t > 0) * (t < 1)


def shirt_paint(x, y, p, u, v):
    c = np.broadcast_to(C['shirt'], x.shape + (3,)).copy()
    f = y < 750
    m = 0
    for k in ((6, 300, -26, 372, 3), (24, 330, -4, 392, 3.5), (-20, 410, 26, 422, 5), (28, 436, -14, 444, 3),
              (-24, 205, -8, 224, 2), (22, 205, 10, 222, 2), (30, 262, 22, 330, 2.4)):
        m = np.maximum(m, tri(x, p, *k))
    c = mix(c, C['shirt2'], m * f * .9)
    c = mix(c, C['shirt2'], sm(24, 40, np.abs(x)) * f * .6)
    top = 183 + 17 * np.maximum(np.cos(u * 2 * PI), 0) ** 1.5
    c = mix(c, C['line'], band(p - top, 7.2, 7.9, .3) * .55)
    return mix(c, C['line'], band(p, 455.6, 456.2, .3) * .5)


JT = np.array([  # row, half width, front, back, y of widest
    [178, 33, 737, 786, 763], [184, 49, 725, 793, 763], [191, 62, 714, 799, 764], [201, 71, 706, 804, 764],
    [218, 75, 700, 809, 764], [250, 77, 692, 814, 764], [290, 80, 686, 820, 763], [330, 87, 682, 826, 762],
    [370, 96, 678, 832, 760], [405, 104, 674, 838, 758], [430, 109, 671, 841, 757], [442, 110, 671, 840, 757],
    [449, 106, 674, 832, 756], [453, 103, 677, 827, 755], [462, 103.5, 676, 828, 755], [476, 103, 677, 827, 755], [479, 102, 679, 825, 755]])
_jt = curve(JT[:, 0], JT[:, 1:])


def jacket():
    cols = 180
    rows = np.r_[np.linspace(178, 440, 60), np.linspace(442, 456, 8), np.linspace(459, 479, 7)]
    G = np.zeros((len(rows), cols, 3))
    n = 2.35
    for i, q in enumerate(rows):
        hw, yf, yb, cy = _jt(q)
        xo = np.interp(q, [178, 205, 250, 479], [24, 28, 28.5, 36])
        a0 = np.arcsin(np.clip(xo / hw, 0, .95) ** (n / 2))
        a = np.linspace(a0, 2 * PI - a0, cols)
        b = np.arange(cols)
        fold = sm(385, 430, q) * (1 - sm(440, 452, q)) * 2.6 * np.sin(a * 17 + np.sin(a * 5) * 1.4) * np.sin(np.clip((a - a0) / .25, 0, 1) * PI / 2)
        rib = sm(451, 455, q) * .9 * np.cos(a * 46)
        drape = 1.6 * np.sin(a * 6 + q * .025) * sm(230, 330, q) * (1 - sm(400, 440, q))
        d = fold + rib + drape
        x, y = superring(0, hw + d, yf - d, yb + d, cy, n, a, 2.25)
        G[i] = np.stack([x, y, np.full(cols, q)], 1)
    m = orient(grid(G), (0, 760, 320))
    body = thicken(m, 2.2).weight(jacket_w)
    # Zipper tape with teeth along both edges, starting where the collar begins
    zips = []
    for col in (0, -1):
        E = G[:, col]
        E = E[E[:, 2] > 238]
        P = spline(E, 150)
        P[:, 1] -= .8
        r = np.where(np.arange(150) % 2, 2.3, 1.5)
        zips.append(tube(P, (0, -1, 0), r, r, 6).weight(jacket_w))
    # Pull tab with a ring, on the character's left edge
    e = G[-1, 0] + [0, -3.5, 0]
    a = np.linspace(0, 2 * PI, 21)[:-1]
    ring = torus(np.stack([e[0] + 5.4 * np.cos(a), 0 * a + e[1], e[2] + 9 + 6.4 * np.sin(a)], 1), 1.2, 8)
    tab = tube([e + [0, 0, -7], e + [0, 0, 3]], (0, -1, 0), 2.6, 1.4, 8)
    pull = join([ring, tab]).weight(lambda V: {'Hips': np.full(len(V), .4), 'Spine': np.full(len(V), .6)})
    return body, G, join(zips), pull


def jacket_paint(x, y, p, u, v):
    c = np.broadcast_to(C['purple'], x.shape + (3,)).copy()
    ax = np.abs(x)
    fr = 1 - sm(735, 790, y)
    f = y < 750
    front = 287 + .42 * np.clip(ax - 28, 0, 99)
    backc = 299 - .42 * ax
    mid = front * fr + backc * (1 - fr)
    d = p - mid
    c = mix(c, C['light'], band(d, -13, 13))
    c = mix(c, C['line'], np.maximum(band(d, -13.6, -12.7, .3), band(d, 12.7, 13.6, .3)) * .7)
    # Fold marks
    m = 0
    for k in ((95, 425, 78, 372, 3.5), (62, 446, 58, 404, 3), (100, 440, 92, 400, 2.5), (84, 330, 60, 352, 2.5)):
        m = np.maximum(m, tri(ax, p, *k) * f)
    for k in ((20, 446, 26, 398, 3.5), (52, 446, 48, 392, 3.5), (82, 446, 70, 380, 4), (0, 446, 0, 410, 2.5), (66, 340, 50, 260, 3), (30, 250, 26, 200, 2)):
        m = np.maximum(m, tri(ax, p, *k) * ~f)
    c = mix(c, C['purple2'], m * .8 * (1 - band(d, -13, 13)))
    # Welt pockets, placket seam, back seam
    px, pq = ax - 82, p - 382
    ca, sa = np.cos(.42), np.sin(.42)
    lo, wi = pq * ca + px * sa, px * ca - pq * sa
    box = lambda L, W: band(lo, -L, L, .4) * band(wi, -W, W, .4) * f
    c = mix(c, C['line'], box(33, 5.6) * .9)
    c = mix(c, C['light'], box(32, 4.7))
    c = mix(c, C['line'], band(ax, 45, 45.7, .3) * f * (p < 452) * .55)
    c = mix(c, C['line'], (1 - sm(.3, .8, ax)) * ~f * band(p, 312, 452) * .6)
    c = mix(c, C['purple2'], (1 - sm(200, 214, p)) * .6)
    # Ribbed hem
    c = mix(c, C['line'], band(p, 451.5, 452.6, .4) * .8)
    a = np.arctan2(x, -(y - 757))
    c = mix(c, C['purple2'], sm(.55, .9, np.cos(a * 46)) * sm(452, 455, p) * .8)
    return c


def sleeve():
    k = np.linspace(-14, T_WRI, 64)
    rad = curve([-14, 10, 45, 85, 125, 170, 205, 228, 240, 246, 252, 262, T_WRI],
                np.array([24, 32, 37, 38.5, 39.5, 41, 39.5, 34, 27, 23.5, 22, 22, 21.5]))
    ax = curve([-14, T_ELB, T_WRI], np.array([SHO - ARM * 14, ELB + [0, 0, 0], WRI]))
    cols = 80
    a = np.arange(cols) * 2 * PI / cols
    G = np.zeros((len(k), cols, 3))
    for i, t in enumerate(k):
        r = rad(t)
        cuff = sm(244, 250, t)
        w = 1.8 * np.sin(a * 3 + t * .05) * sm(30, 80, t) * (1 - sm(215, 240, t))
        w = w + 2.4 * np.sin(a * 13 + 1.5 * np.sin(a * 4)) * sm(195, 228, t) * (1 - cuff) + .8 * np.cos(a * 22) * cuff
        w = w + 2.2 * np.sin(t * .13 + 2 * np.cos(a)) * sm(120, 160, t) * (1 - sm(215, 240, t))
        # a=0 is the outer/top edge, pi/2 the front (-y)
        G[i] = ax(t) + (r + w)[:, None] * (np.cos(a)[:, None] * OUT + np.sin(a)[:, None] * np.array([0, -.93, 0]))
    m = grid(G, True)
    c = np.repeat(ax(k), cols, 0)
    if ((m.V - c) * normals(m.V, m.F)).sum() < 0:
        m.F = [f[::-1] for f in m.F]; m.UV = [u[::-1] for u in m.UV]
    body = thicken(m, 2).weight(arm)
    # Ruffle running down the outer edge
    n = 200
    s = np.linspace(4, 232, n)
    base = ax(s) + (rad(s) - 1.5)[:, None] * OUT
    rows = []
    for q in np.linspace(0, 1, 6):
        ph = s / 228 * 2 * PI * 10.5
        h = 17 * np.sin(np.clip((s + 6) / 30, 0, 1) * PI / 2) * np.sin(np.clip((240 - s) / 30, 0, 1) * PI / 2)
        rows.append(base + OUT * (h * q * (1 + .28 * np.cos(ph)))[:, None] + np.array([0, 1, 0]) * (12 * q ** .8 * np.sin(ph))[:, None]
                    + ARM * (9 * q ** 1.3 * np.sin(ph + .9))[:, None])
    fr = grid(np.array(rows))
    return body, G, thicken(fr, 1.3).weight(arm)


def sleeve_paint(x, y, p, u, v):
    t = (x - SHO[0]) * ARM[0] + (p - SHO[2]) * ARM[2]
    a = np.minimum(u, 1 - u) * 360                       # 0 = ruffle edge, 180 = underarm
    c = np.broadcast_to(C['purple'], x.shape + (3,)).copy()
    lower = np.interp(t, [20, 62, 100, 170, 245], [100, 100, 95, 100, 92])
    lower = np.where(t < 62, np.where(t > 58 - (a - 100) * .34, 100, 181), lower)
    w = sm(-1.2, 1.2, a - 36) * sm(-1.2, 1.2, lower - a) * sm(18, 20, t + (a - 40) * .16) * (1 - sm(244, 245, t))
    c = mix(c, C['light'], w)
    c = mix(c, C['line'], (band(a, 35.2, 36.6, .5) + band(a - lower, -.8, .8, .5)) * band(t, 22, 244) * .55)
    m = 0
    deg = np.degrees
    for k in ((60, 206, 118, 186, 5), (90, 232, 60, 196, 4), (130, 150, 170, 110, 6), (120, 228, 150, 170, 6), (170, 40, 120, 74, 5), (150, 235, 140, 205, 4)):
        m = np.maximum(m, tri(a, t, *k))
    c = mix(c, C['purple2'], m * .8 * (1 - w))
    c = mix(c, C['line'], band(t, 245.5, 246.8, .4) * .8)
    return mix(c, C['purple2'], sm(.5, .9, np.cos(u * 2 * PI * 22)) * sm(247, 250, t) * .8)


def collar():
    half_b = [(29, 693, 252), (30, 715, 214), (32, 740, 192), (28, 764, 186), (15, 780, 184), (0, 785, 184)]
    half_f = [(29.5, 690, 246), (32, 708, 200), (31, 738, 177), (28, 768, 169), (15, 786, 166), (0, 791, 165)]
    half_o = [(80, 697, 224), (87, 716, 219), (87, 746, 210), (76, 786, 204), (45, 809, 203), (0, 818, 204)]
    n = 45

    def full(h):
        h = np.array(h, float)
        o = h[:-1][::-1] * [-1, 1, 1]
        return spline(np.r_[h, o], 2 * n - 1)
    # Same parameter for the three curves so columns line up
    def by_index(h):
        h = np.array(h, float); o = h[:-1][::-1] * [-1, 1, 1]
        P = np.r_[h, o]
        return CubicSpline(np.arange(len(P)), P)(np.linspace(0, len(P) - 1, 2 * n - 1))
    b, f, o = by_index(half_b), by_index(half_f), by_index(half_o)
    rows = [b, b * .5 + f * .5]
    for t in np.linspace(0, 1, 12):
        P = f * (1 - t) + o * t
        P[:, 2] -= 9 * np.sin(t * PI) ** .8 * (1 - .55 * t) * np.interp(np.arange(2 * n - 1), [0, 14, n], [.35, 1, 1])[np.minimum(np.arange(2 * n - 1), np.arange(2 * n - 1)[::-1])]
        P[:, 1] -= 5 * np.sin(t * PI) * np.exp(-(np.minimum(np.arange(2 * n - 1), np.arange(2 * n - 1)[::-1]) / 9.) ** 2)
        rows.append(P)
    G = np.array(rows)
    m = orient(grid(G), (0, 770, 260))
    z = []
    for col in (0, -1):
        P = spline(G[2:, col], 46)
        P[:, 1] -= .6
        r = np.where(np.arange(46) % 2, 2.2, 1.5)
        z.append(tube(P, (0, -1, 0), r, r, 6).weight(only('UpperChest')))
    return thicken(m, 2.4).weight(only('UpperChest')), join(z)


def shorts():
    T = curve([436, 462, 475, 500, 520, 532], np.array([
        [87, 703, 803], [92, 700, 806], [97, 690, 811], [100, 688, 812], [102, 687, 812.5], [103, 687, 812.5]]))
    cols = 64
    a = np.arange(cols) * 2 * PI / cols
    k = np.linspace(0, 1, 34)
    G = np.zeros((34, cols, 3))
    for i, s in enumerate(k):
        q = 436 + 96 * s
        hw, yf, yb = T(q)
        gap = .6 + 1.4 * sm(508, 532, q)
        x, y = superring(0, hw, yf, yb, 752, 2.3, a)
        xx = np.where(np.sin(a) >= 0, x, 0)
        # inner half of the section closes the leg along the centre plane
        inn = np.sin(a) < 0
        yy = np.where(inn, 752 - (752 - yf) * np.where(np.cos(a) > 0, np.cos(a), 0) + (yb - 752) * np.where(np.cos(a) < 0, -np.cos(a), 0), y)
        bul = 5 * np.sin(a) * inn * 0
        side = 3.0 * np.exp(-((a - PI / 2) / .16) ** 2) * sm(498, 532, q)       # side vent
        G[i] = np.stack([np.maximum(xx, gap) + bul - side * 1.2, yy, q - 9 * np.exp(-((a - PI / 2) / .13) ** 2) * sm(.6, 1, s) + 0 * a], 1)
    m = orient(grid(G, True), (50, 752, 485))
    return thicken(m, 1.8).weight(lambda V: {k: v for k, v in leg(V * [1, 1, 1] + [0, 0, 6]).items() if k in ('Hips', 'LeftUpperLeg')}), G


def shorts_paint(x, y, p, u, v):
    c = np.broadcast_to(C['purple'], x.shape + (3,)).copy()
    a = u * 2 * PI
    d = np.abs(a - PI / 2)
    for k in ((8, 470, 40, 492, 2.5), (6, 482, 26, 512, 2.5)):
        c = mix(c, C['purple2'], tri(x, p, *k) * .8)
    c = mix(c, C['purple2'], (1 - sm(478, 492, p)) * .7)
    # Rounded white piping along hem and vent
    e = 532 - 26 * np.exp(-(d / .20) ** 2)
    m = np.maximum(sm(-.5, .5, p - (e - 7)), band(d, .10, .19, .012) * (p > 470))
    c = mix(c, C['line'], sm(-.5, .5, p - (e - 8.2)) * .7)
    return mix(c, C['white'], m)


def warmer():
    t = np.array([[748, 70, 26.5, 739, 797], [776, 70.5, 27, 738, 797], [781, 71, 28.5, 737, 798], [794, 72, 33, 734, 802],
                  [812, 73, 30.5, 736, 800], [832, 74, 33, 733, 803], [848, 74, 39, 727, 806], [864, 74, 34, 730, 802],
                  [884, 74, 41, 721, 809], [899, 74, 37.5, 725, 806], [914, 73, 40, 724, 808], [926, 72, 36, 730, 803]])

    def wob(q, a):
        return (.8 * np.cos(a * 26) * (1 - sm(774, 778, q)) + sm(790, 830, q) * (1 - sm(912, 926, q))
                * (2.2 * np.sin(q * .16 + 2.2 * np.cos(a - .6)) + 1.4 * np.sin(q * .24 - 2 * np.sin(a) + 1)))
    G = limb(np.linspace(748, 926, 80), t, 72, wob)
    a = np.arange(72) * 2 * PI / 72
    G[..., 2] += -7 * np.maximum(np.cos(a), 0) ** 2 * sm(900, 926, G[..., 2])   # lifts over the laces
    m = orient(grid(G, True))
    return thicken(m, 2.2).weight(lambda V: {'LeftLowerLeg': 1 - .35 * sm(890, 926, V[:, 2]), 'LeftFoot': .35 * sm(890, 926, V[:, 2])}), G


def warmer_paint(x, y, p, u, v):
    c = np.broadcast_to(C['purple'], x.shape + (3,)).copy()
    d = (u - .25) * 360
    st = band(d, -17, 9, .8)
    m = 0
    for k in ((-60, 846, 10, 836, 5), (-50, 818, 0, 800, 3), (-70, 880, 0, 872, 5), (-20, 905, 40, 892, 3), (150, 846, 90, 836, 5), (160, 884, 100, 872, 5), (170, 815, 120, 806, 4)):
        m = np.maximum(m, tri(np.where(u > .75, u - 1, u) * 360, p, *k))
    m = np.maximum(m, tri(-np.where(u > .5, u - 1, u) * 360, p, 20, 850, 120, 838, 5))
    m = np.maximum(m, tri(-np.where(u > .5, u - 1, u) * 360, p, 30, 886, 150, 874, 5))
    c = mix(c, C['light'], st)
    c = mix(c, C['line'], (band(d, -17.8, -16.2, .5) + band(d, 8.2, 9.8, .5)) * .6)
    c = mix(c, C['purple2'], m * .85 * (1 - st * .6))
    c = mix(c, C['line'], band(p, 776, 777.2, .4) * .8)
    return mix(c, C['purple2'], sm(.5, .9, np.cos(u * 2 * PI * 26)) * (1 - sm(773, 776, p)) * .75)


def shoe():
    cols = 120
    a = np.arange(cols) * 2 * PI / cols
    X0 = 71

    def outline(sc_y, sc_x):
        s, c_ = np.sin(a), np.cos(a)
        x = np.sign(s) * np.abs(s) ** .82 * 37
        y = -np.sign(c_) * np.abs(c_) ** .86 * 77.5
        waist = 1 - .10 * np.exp(-((y - 16) / 20) ** 2)
        return x * waist * sc_x, y * sc_y
    rows = []
    sq = (np.cos(a * 15) > .72).astype(float)
    for p, sy, sx, tr in ((962, .93, .9, 0), (964.5, .98, .97, 0), (970, 1, 1, 0), (977, 1, 1, 0), (979, 1, 1, .4), (984, 1.0, 1.0, 1), (994, 1.0, 1.0, 1), (1000, .985, .975, 1), (1003, .95, .93, 1)):
        x, y = outline(sy, sx)
        k = 1 - .055 * sq * tr
        x, y = x * k, y * k
        arch = 10 * np.exp(-((y - 18) / 13) ** 4) * sm(980, 1003, p)
        toe = 3.5 * sm(-55, -77, y) * sm(975, 1003, p)
        rise = 5 * np.exp(-((y - 38) / 14) ** 2) * (p < 970)
        rows.append(np.stack([X0 + x, 735 + y, p - arch - toe - rise * .6], 1))
    S = np.array(rows)
    sole = orient(grid(S, True, True, True), (X0, 735, 982)).weight(leg)
    t = curve([0, .12, .28, .42, .55, .7, .85, 1], np.array([  # row, front, back, half width
        [966, 664, 806, 34], [955, 665, 805, 34], [946, 673, 803, 32.5], [938, 689, 801, 31], [929, 705, 799, 29.5],
        [918, 722, 797, 27.5], [908, 733, 797, 26], [896, 739, 797, 25]]))
    G = []
    for s in np.linspace(0, 1, 40):
        q, yf, yb, hw = t(s)
        x, y = superring(X0, hw, yf, yb, yb - 38 - 10 * (1 - s), 2.35, a)
        slope = 0
        G.append(np.stack([x, y, np.full(cols, q)], 1))
    G = np.array(G)
    up = orient(grid(G, True, False, True), (X0, 745, 940)).weight(leg)
    # Laces follow the instep
    pf = curve([896, 908, 918, 929, 938, 946, 955], np.array([739, 733, 722, 705, 689, 673, 665.]))
    lac = []
    for i, q in enumerate((937, 929.5, 922)):
        for sg in (-1, 1):
            w = 13 - i
            pts = [(X0 - sg * w, pf(q + 3) + 7, q + 3), (X0 - sg * w * .5, pf(q + 1) - .5, q + .5), (X0, pf(q) - 2.6, q - 1), (X0 + sg * w * .5, pf(q - 2) - 1, q - 3), (X0 + sg * w, pf(q - 4) + 5, q - 4)]
            lac.append(tube(spline(pts, 12), (0, -1, -1), 2.0, 1.4, 8))
    c0 = np.array([X0, pf(916) - 4, 914])
    for sg in (-1, 1):
        lp = c0 + np.array([[0, 0, 0], [sg * 7, -3, -5], [sg * 16, -3, -4], [sg * 20, -2, 3], [sg * 14, -4, 6], [sg * 6, -3, 3], [0, 0, 1]])
        lac.append(tube(spline(lp, 30), (0, -1, 0), 1.9, 1.5, 8))
        en = c0 + np.array([[0, 0, 0], [sg * 5, -5, 7], [sg * 11, -8, 15], [sg * 14, -11, 22]])
        lac.append(tube(spline(en, 14), (0, -1, 0), 1.7, 1.4, 8))
    lac.append(tube([c0 + [-3.6, -1.5, 0], c0 + [3.6, -1.5, 0]], (0, -1, 0), 3.2, 3.0, 10))
    # Tongue
    P = spline([(X0, 728, 922), (X0, 731, 908), (X0, 733, 897)], 8)
    lac.append(tube(P, (0, -1, 0), 13, 4, 14))
    return sole, S, up, G, join(lac).weight(leg)


def shoe_paint(x, y, p, u, v):
    c = np.broadcast_to(C['white'], x.shape + (3,)).copy()
    dx = np.abs(x - 71)
    toe = sm(-.6, .6, 688 + .10 * dx - y) * sm(-.5, .5, p - 948.5)
    side = sm(-.7, .7, (p - 930) - .62 * (735 - y)) * sm(-.7, .7, 757 - (944 - p) * .2 - y) * sm(-.7, .7, y - 704) * sm(.5, 1.5, dx - 10)
    heel = 1 - sm(.92, 1.02, np.hypot((y - 806) / 21, (p - 962) / 21))
    coll = sm(-.6, .6, 917 - p) * sm(738, 744, y)
    for m in (toe, side, heel, coll):
        c = mix(c, C['line'], band(m, .15, .5, .1) * .5)
        c = mix(c, C['purple'], m)
    c = mix(c, C['line'], band(np.hypot((y - 806) / 34, (p - 966) / 52), .985, 1.005, .008) * .6)
    c = mix(c, C['line'], band(y - .1 * dx, 688, 689, .3) * (p > 940) * .7)
    return c


def sole_paint(x, y, p, u, v):
    c = np.broadcast_to(C['white'], x.shape + (3,)).copy()
    c = mix(c, C['purple2'], (np.cos(u * 2 * PI * 15) > .72) * sm(979, 983, p) * .75)
    c = mix(c, C['line'], band(p, 970.6, 971.5, .3) * .4)
    return mix(c, C['shirt2'], sm(1000, 1003, p))


def choker():
    a = np.arange(48) * 2 * PI / 48
    G = []
    for dp, r in ((-3, 17.4), (-3, 18.6), (3, 18.8), (3, 17.4)):
        G.append(np.stack([r * np.sin(a), 759 - (r + 2) * np.cos(a), 172 + dp + 2.5 * np.cos(a)], 1))
    band_ = orient(grid(np.array(G), True), (0, 759, 172)).weight(only('Neck'))
    b = np.linspace(0, 2 * PI, 25)[:-1]
    ring = torus(np.stack([5.2 * np.cos(b), 0 * b + 737, 175 + 5.2 * np.sin(b)], 1), 1.25, 8).weight(only('Neck'))
    return band_, ring


# ---------------------------------------------------------------- hands
Y = np.array([0, 1., 0])
FINGERS = {}


def _finger(base, d, lens, r):
    P = [np.asarray(base, float)]
    for i, l in enumerate(lens):
        P.append(P[-1] + d[i] * l)
    return np.array(P), r


def hand_layout():
    n = lambda v: v / np.linalg.norm(v)
    down = n(ARM + OUT * .05)
    inn = -OUT
    for nm, y, ln, r, sp in (('Index', -11.5, (13, 9.5, 8.5), 3.9, -.10), ('Middle', -3.8, (14.5, 10.5, 9), 4.0, -.02),
                             ('Ring', 3.9, (13.5, 9.8, 8.5), 3.8, .06), ('Little', 11, (10.5, 7.8, 7), 3.3, .16)):
        b = WRI + ARM * (35 - .02 * y * y) + Y * y
        ds = [n(down + Y * sp + inn * k) for k in (.02, .10, .18)]
        FINGERS[nm] = _finger(b, ds, ln, r)
    b = WRI + ARM * 9 - Y * 11 + inn * 3
    FINGERS['Thumb'] = _finger(b, [n(ARM * .8 - Y * .75 + inn * .35), n(ARM * .95 - Y * .45 + inn * .3), n(ARM - Y * .2 + inn * .2)], (13, 11, 9.5), 4.5)


hand_layout()


def hand_solids():
    """Overlapping closed pieces; build.py fuses them with a voxel remesh."""
    ps = []
    s = np.linspace(-16, 37, 14)
    w = np.interp(s, [-16, 0, 14, 30, 37], [10.5, 11, 15.5, 16.2, 14.5])
    t = np.interp(s, [-16, 0, 14, 30, 37], [8.5, 8, 7.2, 5.8, 4.4])
    ps.append(tube(WRI + ARM * s[:, None], OUT, w, t, 20))
    for nm, (P, r) in FINGERS.items():
        path = np.r_[[P[0] - (P[1] - P[0]) * .45], P]
        q = spline(path, 16)
        tail = q[-1] + (q[-1] - q[-2]) / np.linalg.norm(q[-1] - q[-2]) * r * np.array([.35, .6])[:, None]
        q = np.r_[q, tail]
        rr = np.r_[r * np.linspace(1.08, .86, 16), r * .66, r * .3]
        ps.append(tube(q, OUT, rr, rr * .97, 12))
    return ps


def hand_w(V):
    segs = {'LeftHand': (WRI - ARM * 2, WRI + ARM * 30)}
    for nm, (P, r) in FINGERS.items():
        for i in range(3):
            segs[f'Left{nm}{i + 1}'] = (P[i], P[i + 1])
    D = []
    for a, b in segs.values():
        t = np.clip(((V - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
        D.append(np.linalg.norm(V - (a + (b - a) * t[:, None]), axis=1))
    D = np.array(D)
    D[0] = np.maximum(D[0] - 9, .4)
    w = 1 / np.maximum(D, .6) ** 5
    w /= w.sum(0)
    w[w < .03] = 0
    w /= w.sum(0)
    out = dict(zip(segs, w))
    k = 1 - sm(-6, 4, (V - WRI) @ ARM)
    return blend(out, {'LeftLowerArm': np.ones(len(V))}, k)


# ---------------------------------------------------------------- skeleton (joints in sheet units)
def skeleton():
    J = lambda *v: np.array(v, float)
    B = {}                                     # name: (head, tail, parent)
    B['Hips'] = (J(0, 757, 475), J(0, 758, 440), None)
    B['Spine'] = (J(0, 758, 440), J(0, 760, 380), 'Hips')
    B['Chest'] = (J(0, 760, 380), J(0, 762, 300), 'Spine')
    B['UpperChest'] = (J(0, 762, 300), J(0, 763, 190), 'Chest')
    B['Neck'] = (J(0, 763, 190), J(0, 760, 156), 'UpperChest')
    B['Head'] = (J(0, 760, 156), J(0, 762, 10), 'Neck')
    L = {}
    L['LeftShoulder'] = (J(14, 763, 203), SHO, 'UpperChest')
    L['LeftUpperArm'] = (SHO, ELB, 'LeftShoulder')
    L['LeftLowerArm'] = (ELB, WRI, 'LeftUpperArm')
    L['LeftHand'] = (WRI, WRI + ARM * 34, 'LeftLowerArm')
    for nm, (P, r) in FINGERS.items():
        for i in range(3):
            L[f'Left{nm}{i + 1}'] = (P[i], P[i + 1], f'Left{nm}{i}' if i else 'LeftHand')
    L['LeftUpperLeg'] = (J(47, 752, 488), J(55, 752, 655), 'Hips')
    L['LeftLowerLeg'] = (J(55, 752, 655), J(71, 770, 930), 'LeftUpperLeg')
    L['LeftFoot'] = (J(71, 770, 930), J(71, 696, 985), 'LeftLowerLeg')
    L['LeftToes'] = (J(71, 696, 985), J(71, 662, 988), 'LeftFoot')
    L['LeftHairTail'] = (TIE, TIE + [28, 16, 12], 'Head')
    L['LeftHairTailTip'] = (TIE + [28, 16, 12], TIE + [27, 14, 54], 'LeftHairTail')
    L['LeftHairSide'] = (H(60, 85), H(57, 160, -6), 'Head')
    L['LeftHairBack'] = (H(115, 80, -4), H(115, 158, -4), 'Head')
    B['HairBack'] = (H(180, 80, -4), H(180, 158, -4), 'Head')
    for k, (a, b, par) in L.items():
        B[k] = (a, b, par)
        m = J(-1, 1, 1)
        B[k.replace('Left', 'Right')] = (a * m, b * m, par.replace('Left', 'Right'))
    return B


# ---------------------------------------------------------------- assembly
def build_parts(fuse):
    """Returns [(material, Mesh, texture or None, flat colour)]. fuse = voxel union."""
    out = []
    both = lambda m: join([m, m.mirror()])
    hd = head_grid()
    out.append(('Face', orient(grid(hd, True, True, True), (0, 765, 90)).weight(only('Head')), bake(hd, face_paint, 2048, 1024, True), None))
    e, lash, eg = eye_parts()
    for m in (e, lash):
        m.weight(only('Head'))
    er = e.mirror()
    out.append(('Eyes', join([e, er]), bake(eg, eye_paint, 512, 512, False), None))
    out.append(('Lashes', both(lash), None, C['dark']))
    out.append(('Mouth', mouth().weight(only('Head')), None, hexc('b9616e')))
    out.append(('EarInner', both(ear_inner().weight(only('Head'))), None, C['skin2']))
    hv, hf = fuse(hand_solids())
    hand = Mesh(hv, hf, [[(0, 0)] * len(f) for f in hf]).weight(hand_w)
    out.append(('Skin', join([neck().weight(torso), both(ear().weight(only('Head'))), both(hand)]), None, C['skin']))
    lg, G = legs()
    out.append(('Legs', both(lg), bake(G, leg_paint, 512, 1024, True), None))
    un, UG, tp, TG, locks, ties = hair_parts()
    out.append(('HairUnder', un, bake(UG, cap_paint, 1024, 512, True), None))
    out.append(('HairTop', tp, bake(TG, cap_paint, 2048, 512, False), None))
    out.append(('Hair', locks, bake(np.zeros((2, 2, 3)), hair_ramp, 64, 256, False), None))
    sh, G = shirt()
    out.append(('Shirt', sh, bake(G, shirt_paint, 1024, 1024, True), None))
    jk, G, zp, pull = jacket()
    out.append(('Jacket', jk, bake(G, jacket_paint, 2048, 1024, False), None))
    sl, G, fr = sleeve()
    out.append(('Sleeves', both(sl), bake(G, sleeve_paint, 1024, 1024, True), None))
    co, cz = collar()
    bandm, ring = choker()
    out.append(('Trim', join([both(fr), zp, cz]), None, C['light']))
    out.append(('Accent', join([co, bandm]), None, C['purple']))
    out.append(('Ties', ties, None, hexc('c4b0ea')))
    out.append(('Metal', join([pull, ring]), None, C['metal']))
    so, G = shorts()
    out.append(('Shorts', both(so), bake(G, shorts_paint, 1024, 512, True), None))
    wa, G = warmer()
    out.append(('LegWarmers', both(wa), bake(G, warmer_paint, 1024, 1024, True), None))
    sole, SG, up, G, lac = shoe()
    out.append(('Shoes', both(up), bake(G, shoe_paint, 1024, 512, True), None))
    out.append(('Soles', both(sole), bake(SG, sole_paint, 1024, 256, True), None))
    out.append(('Laces', both(lac), None, C['white']))
    return out
