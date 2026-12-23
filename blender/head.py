"""Head, face features, ears, neck and choker. x is measured from sheet column 324.5."""
import numpy as np
from scipy.ndimage import map_coordinates

import rig
from geo import *

SKIN, SKIN_SH, PINK = hexc('fceae6'), hexc('eccbc8'), hexc('f7c9c6')

# row, half width, front, back, y of the widest point, exponent
FACE = np.array([
    [16, 3, 757, 770, 763, 2.0], [19, 13, 743, 786, 763, 2.0], [26, 25, 729, 802, 763, 2.1], [38, 35.5, 717, 815, 764, 2.2],
    [52, 41.5, 709.5, 824, 765, 2.3], [66, 45, 704.5, 828, 765, 2.35], [80, 47, 701.8, 829, 765, 2.4],
    [92, 47.8, 701.4, 828, 765, 2.5], [100, 47.4, 702, 826, 765, 2.6], [110, 45.5, 702.6, 821, 764, 2.55],
    [118, 42.4, 701.2, 813, 762, 2.3], [125, 39.2, 699.6, 804, 760, 2.2], [130, 37.2, 698.7, 796, 757, 2.1],
    [134, 35.0, 698.4, 789, 754, 2.05], [137.5, 32.6, 699.1, 781, 750, 2.0], [141, 29.2, 700.2, 773, 744, 1.95],
    [145.5, 23.8, 701.8, 761, 735, 1.9], [150.5, 16.2, 704.4, 746, 725, 1.9], [154.5, 8.7, 707.0, 734, 717, 1.9],
    [157, 3.6, 709.6, 724, 713.5, 2.0], [158.2, .8, 711.5, 716, 713, 2.0]])
_face = curve(FACE)
_nose = curve([[106, 0], [109, .3], [113, 1.7], [116, 4.8], [118.5, 7.7], [120.5, 8.5], [122.3, 7.4], [125, 4.2], [128, 2.0], [131, .7], [134, 0]])
_lips = curve([[122, 0], [128, 2.0], [133, 2.3], [137, 1.7], [139, .7], [141.5, 1.3], [146, 0]])


def section(q, a):
    hw, yf, yb, cy, n = _face(q)
    x, y = ring4(-hw, hw, yf, yb, a, n, yc=cy)
    f = np.cos(a) > 0
    nose = _nose(q) * np.exp(-(x / np.interp(q, [108, 121, 128], [3.0, 4.1, 5.5])) ** 2)
    lips = _lips(q) * np.exp(-(x / 9) ** 2)
    sock = 4.6 * bump(np.abs(x), 24, 11) * bump(q, 105, 9.5)
    return x, y + (sock - nose - lips) * f


def rows(n):
    """Rows spaced by arc length along the profile, so the chin stays round."""
    q = np.linspace(16, 158.2, 600)
    t = _face(q)
    s = np.r_[0, np.cumsum(np.sqrt(np.diff(q) ** 2 + np.diff(t[:, 0]) ** 2 + .3 * np.diff(t[:, 1]) ** 2))]
    return np.interp(np.linspace(0, s[-1], n), s, q)


def head_grid(nr, nc):
    a = np.arange(nc) * 2 * PI / nc
    return np.array([np.stack([*section(q, a), np.full(nc, q)], 1) for q in rows(nr)])


def _height():
    """Front of the face as a height map over x -52..52, rows 60..158."""
    xs, ps = np.linspace(-52, 52, 417), np.linspace(60, 158, 393)
    a = np.linspace(-PI / 2, PI / 2, 241)
    H = np.zeros((len(ps), len(xs)))
    for i, q in enumerate(ps):
        x, y = section(q, a)
        H[i] = np.interp(xs, x, y)
    return H


HEIGHT = _height()


def on_face(x, p, lift=0.0):
    """Project (x, row) onto the front of the head, lifted towards the viewer."""
    x, p, lift = np.broadcast_arrays(np.asarray(x, float), np.asarray(p, float), np.asarray(lift, float))
    y = map_coordinates(HEIGHT, [(p - 60) * 4, (x + 52) * 4], order=1, mode='nearest')
    return np.stack([x, y - lift, p], -1)


FACE_INK = Sheet(-52, 76, 52, 160, 14)
FACE_INK.line([(15.8, 96.2), (18.5, 94.6), (22, 93.7), (26, 93.5), (30, 94.2), (33, 95.4)], w=.75, taper=(.3, .5))
FACE_INK.line([(-15.8, 96.2), (-18.5, 94.6), (-22, 93.7), (-26, 93.5), (-30, 94.2), (-33, 95.4)], w=.75, taper=(.3, .5))
FACE_INK.done()


def face_paint(q):
    c = flat(q, SKIN)
    f, ax = q.y < 752, np.abs(q.x)
    c = mix(c, PINK, .42 * np.exp(-((ax - 29) / 10) ** 2 - ((q.p - 122) / 6) ** 2) * f)
    c = mix(c, np.ones(3), .8 * np.exp(-(q.x / 1.5) ** 2 - ((q.p - 118.6) / 1.7) ** 2) * f)
    c = mix(c, hexc('d99c98'), .85 * np.exp(-(q.x / .85) ** 2 - ((q.p - 123.6) / .8) ** 2) * f)
    c = mix(c, hexc('a9807f'), FACE_INK(q.x, q.p, 'ink') * .8 * f)
    # Shadow of the fringe on the forehead and of the jaw underneath
    c = mix(c, SKIN_SH, (1 - sm(84, 93, q.p + .06 * ax)) * .75 * f)
    return mix(c, SKIN_SH, sm(.55, .9, q.np) * (q.p > 140) * .9)


# ------------------------------------------------------------------ eyes (her left one, x > 0)
EYE = np.array([24.0, 105.0])
LID_TOP = [(13.6, 103.4), (15.4, 100.0), (19.3, 97.2), (24.3, 96.0), (29.3, 96.2), (33.6, 97.7), (36.8, 99.7), (39.2, 101.3), (42.4, 102.0)]
LID_BOT = [(13.6, 103.6), (15.9, 101.9), (19.3, 100.4), (24.3, 99.5), (29.0, 99.9), (32.9, 101.3), (35.6, 103.0), (38.2, 103.9), (42.4, 102.3)]
SHUT = [(13.8, 107.8), (16.0, 110.0), (19.8, 112.2), (25.0, 113.4), (30.0, 113.0), (34.2, 111.3), (37.2, 109.4), (39.3, 108.4), (42.3, 107.6)]
_lid = curve([(14.2, 103.6)] + LID_BOT[1:7] + [(37.2, 104.4)])
_low = curve([(14.2, 104.2), (15.0, 108.6), (16.8, 112.4), (19.6, 114.8), (23.5, 115.8), (28, 115.5), (31.5, 114.0), (34.2, 111.2), (36.1, 107.6), (37.2, 104.6)])
_shut = curve(SHUT)


def eye_paint(q):
    x, p = q.x, q.p
    c = flat(q, hexc('fcfaff'))
    top = _lid(x)
    c = mix(c, hexc('cfc6e2'), 1 - sm(1.2, 4.2, p - top))
    dx, dy = (x - EYE[0]) / 7.9, (p - EYE[1]) / 10.6
    r = np.sqrt(dx ** 2 + dy ** 2)
    g = (dy + 1) / 2
    iris = mix(np.broadcast_to(hexc('7a57ad'), c.shape), hexc('9b78cc'), sm(.2, .5, g))
    iris = mix(iris, hexc('c7a2e4'), sm(.46, .66, g))
    iris = mix(iris, hexc('ecd5f3'), sm(.68, .95, g))
    iris = mix(iris, hexc('6b4a9f'), sm(.82, .93, r) * (.9 - .5 * sm(.45, 1, g)))
    # Pupil: a dark drop with softer rays below it
    pupil = np.sqrt((dx / .26) ** 2 + ((dy + .02) / .34) ** 2)
    iris = mix(iris, hexc('8a63bd'), (1 - sm(.7, 1.3, np.sqrt((dx / .5) ** 2 + ((dy + .1) / .5) ** 2))) * .7)
    iris = mix(iris, hexc('53318f'), 1 - sm(.8, 1.12, pupil))
    c = mix(c, iris, 1 - sm(.97, 1.03, r))
    h1 = np.sqrt(((x - EYE[0] + 3.5) / 1.7) ** 2 + ((p - 101.8) / 1.9) ** 2)
    h2 = np.sqrt(((x - EYE[0] - 2.4) / .9) ** 2 + ((p - 103.2) / 1.1) ** 2)
    return mix(c, np.ones(3), np.maximum(1 - sm(.8, 1.1, h1), (1 - sm(.75, 1.15, h2)) * .9))


def eye_parts():
    x = EYE[0] + 1.7 - 11.5 * np.cos(np.linspace(0, PI, 31))
    t = np.linspace(0, 1, 15)[:, None]
    a, b, s = _lid(x) - .5, _low(x), _shut(x)
    G = on_face(np.broadcast_to(x, (15, 31)), a + (b - a) * t, .5)
    K = on_face(np.broadcast_to(x, (15, 31)), s - .5 + t * .8, .2)
    front = (24, 770, 106)
    eye = orient(grid(G), front)
    eye.keys['Blink'] = K.reshape(-1, 3)

    def ribbon(top, bot, top2, bot2, n=48, lifts=(.7, 1.5, 1.5, .8)):
        k, l = np.linspace(0, 1, len(lifts))[:, None], np.array(lifts)[:, None]
        A, B, A2, B2 = (spline(q, n, False)[None] for q in (top, bot, top2, bot2))
        m = orient(grid(on_face(*np.moveaxis(A + (B - A) * k[..., None], -1, 0), l)), front)
        m.keys['Blink'] = on_face(*np.moveaxis(A2 + (B2 - A2) * k[..., None], -1, 0), l).reshape(-1, 3)
        return m
    up = lambda pts, d: [(u, v + d * w) for (u, v), w in zip(pts, (.1, .7, 1, 1, 1, 1, .9, .7, .1))]
    lash = [ribbon(LID_TOP, LID_BOT, up(SHUT, -1.3), up(SHUT, 1.0))]
    # Outer corner stroke that turns down and tapers off
    lash.append(ribbon([(37.2, 101.8), (36.6, 104.5), (35.7, 107.6), (34.4, 110.6)], [(39.6, 102.2), (38.7, 105.3), (37.0, 108.2), (34.6, 110.8)],
                       [(37.2, 109.2), (37.0, 109.6), (36.6, 109.9), (36.0, 110.4)], [(39.0, 108.8), (38.2, 109.6), (37.2, 110.2), (36.1, 110.6)], 16))
    # Lower lid
    low = ribbon([(18.8, 114.9), (22, 115.6), (26, 115.7), (30.4, 114.9)], [(18.8, 115.1), (22, 116.3), (26, 116.4), (30.4, 115.1)],
                 [(18.8, 112.4), (22, 113.2), (26, 113.6), (30.4, 113.1)], [(18.8, 112.6), (22, 113.4), (26, 113.8), (30.4, 113.3)], 20, (.6, .8, .6))
    return eye, join(lash), low, G


def brow():
    top = spline([(13.6, 83.6), (19, 82.2), (26, 81.9), (33, 83.2), (39, 85.7)], 30, False)
    w = 1.25 * np.sin(np.linspace(.12, PI - .05, 30)) ** .6
    k = np.array([0, .5, 1])[:, None]
    return orient(grid(on_face(np.broadcast_to(top[:, 0], (3, 30)), top[:, 1] + w * k, np.array([.5, .9, .5])[:, None])), (24, 770, 84))


def mouth():
    s = np.linspace(-1, 1, 25)
    k = np.linspace(0, 1, 8)[:, None]

    def shape(w, curl, op, line):
        round_ = np.sqrt(np.clip(1 - s ** 2, 0, 1))
        mid = 138.0 - curl * s ** 2 + curl * .35
        return on_face(np.broadcast_to(s * w, (8, 25)), mid - line * .5 + (line * (.4 + .6 * round_) + op * round_) * k, .4)
    m = orient(grid(shape(6.2, .3, 0, .75)), (0, 760, 138))
    m.keys['Smile'] = shape(8.6, 2.6, .2, .95).reshape(-1, 3)
    m.keys['MouthOpen'] = shape(5.6, .6, 7.2, .9).reshape(-1, 3)
    return m, shape(5.6, .6, 7.2, .9)


def mouth_paint(q):
    c = mix(flat(q, hexc('b98485')), hexc('bd777b'), sm(.1, .4, q.v))
    return mix(c, hexc('e39a9c'), sm(.55, .62, q.v + .25 * (q.u - .5) ** 2))


# ------------------------------------------------------------------ ears
EAR = [(755, 126), (754, 116), (753.5, 106), (757, 99), (761, 95.8), (765, 94.6), (769, 95.6), (773, 99), (776, 105), (777, 111),
       (775.5, 117), (771.5, 122), (766.5, 126.5), (761, 130), (757.5, 129.4)]
EAR_INK = Sheet(748, 90, 782, 134, 12)
EAR_INK.fold([(760.5, 104), (764.5, 100), (769.5, 100), (773, 105), (772.8, 111), (769, 116), (763.5, 119), (758.5, 122.5), (759, 117), (761.5, 113), (760, 108.5)])
EAR_INK.line([(760, 108.5), (764, 108.7), (767.5, 111), (768.6, 114.4), (765, 117)], [(757.5, 104.5), (761, 100.4), (766, 98.4), (771, 100.3), (774, 105)], w=.8, taper=(.3, .4))
EAR_INK.done()


def ear():
    o = spline(EAR + EAR[:1], 41)[:-1]
    c = np.array([764.5, 112])
    g = []
    for r, h in ((.80, -3.4), (.97, -1.6), (1.0, 0), (.96, 1.0), (.88, 1.1), (.76, .1), (.55, -1.2), (.25, -1.4)):
        q = c + (o - c) * r
        g.append(np.stack([46.2 + (q[:, 0] - 755) * .47 + h * .9, q[:, 0] - h * .43, q[:, 1]], 1))
    g = np.array(g)
    m = grid(g, True, True, True)
    return (m if normals(m)[-1, 0] > 0 else m.flipped()), g


def ear_paint(q):
    on = q.v > .3
    c = mix(flat(q, SKIN), hexc('f0cbc7'), EAR_INK(q.y, q.p) * on)
    return mix(c, hexc('b98a8c'), EAR_INK(q.y, q.p, 'ink') * .8 * on)


# ------------------------------------------------------------------ neck and choker
_neck = curve([[136, 14.8, 744, 772], [150, 15.4, 742, 773.5], [160, 15.6, 741, 774.5], [169, 16, 741.2, 776.4], [174, 17.4, 741.2, 778],
               [178, 21, 740.8, 780], [183, 28.4, 739, 783], [187, 33.6, 736, 784.6], [192, 40, 731.4, 786], [200, 48, 725, 788], [215, 54, 716.6, 789]])
NECK_INK = Sheet(-40, 140, 40, 216, 8)
NECK_INK.line([(-20.5, 192.3), (-15, 192.8), (-10, 193.6), (-7, 196.4)], [(20.5, 192.3), (15, 192.8), (10, 193.6), (7, 196.4)], w=.9, taper=(.5, .3)).done()


def neck():
    a = np.arange(48) * 2 * PI / 48
    G = np.array([np.stack([*ring4(-w, w, f, b, a, 2.1), np.full(48, q)], 1) for q in np.linspace(136, 215, 34) for w, f, b in [_neck(q)]])
    return orient(grid(G, True)), G


def neck_paint(q):
    c = mix(flat(q, SKIN), SKIN_SH, 1 - sm(166, 170, q.p - .02 * q.x ** 2))
    c = mix(c, SKIN_SH, band(q.p, 176, 181.5, 1.2) * .75)
    c = mix(c, SKIN_SH, (q.y > 760) * sm(172, 180, q.p) * .6)
    return mix(c, hexc('dca9a4'), NECK_INK(q.x, q.p, 'ink') * (q.y < 755) * .9)


def choker():
    a = np.linspace(.36, 2 * PI - .36, 57)                     # open at the front, where the ring sits
    tilt = lambda y: 171.6 - (y - 741) * .175                 # rises towards the back
    G = []
    for d, r in ((-3.7, -.2), (-3.9, .9), (-3.2, 1.7), (3.2, 1.7), (3.9, .9), (3.7, -.2)):
        x, y = ring4(-16.2 - r, 16.2 + r, 740.8 - r, 776.5 + r, a, 2.1)
        G.append(np.stack([x, y, tilt(y) + d], 1))
    strap = orient(thicken(orient(grid(np.array(G)), (0, 758, 168)), .8), (0, 758, 168))
    b = np.linspace(0, 2 * PI, 33)[:-1]
    ring = torus(np.stack([4.6 * np.cos(b), 739 - .16 * 4.6 * np.sin(b), 173.4 + 4.6 * np.sin(b)], 1), .85, 8)
    # Two small loops that hold the ring to the strap
    clips = [tube([(s * 5.7, 739.6, 170.2), (s * 6.1, 739.2, 173.4), (s * 5.7, 739.6, 176.6)], (0, -1, 0), .8, .9, 8) for s in (-1, 1)]
    return strap, join([ring] + clips)
