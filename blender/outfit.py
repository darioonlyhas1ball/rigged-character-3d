"""Jacket, collar, sleeves with ruffles, zipper, shirt and shorts.

Fold shapes and seam lines are traced from the sheet: F() takes pixels of the front
view and B() pixels of the back view, both on the side that shows her left when mirrored."""
import numpy as np
from scipy.spatial import cKDTree

import rig
from geo import *

LILAC, LILAC_SH, WHITE, WHITE_SH = hexc('d5c7ea'), hexc('b9aad3'), hexc('eee6f5'), hexc('d6c9e3')
INK, INNER = hexc('665a78'), hexc('ab9dc3')
F = lambda pts: [(324 - x, p) for x, p in pts]
B = lambda pts: [(1213.5 - x, p) for x, p in pts]


def views(q, lo=.38, hi=.62):
    f, b = sm(lo, hi, -q.ny), sm(lo, hi, q.ny)
    return f, 1 - f - b, b


class Traced:
    """Three sheets (front, side, back) that share one set of view weights."""

    def __init__(self, p0, p1, w=125, y=(650, 850)):
        self.f, self.s, self.b = Sheet(-8, p0, w, p1), Sheet(y[0], p0, y[1], p1), Sheet(-8, p0, w, p1)

    def done(self):
        for s in (self.f, self.s, self.b):
            s.done(.3)
        return self

    def __call__(self, q, which, x=None):
        x = np.abs(q.x) if x is None else x
        f, s, b = views(q)
        return self.f(x, q.p, which) * f + self.s(q.y, q.p, which) * s + self.b(x, q.p, which) * b


def ink(c, m, a=.85):
    return mix(c, INK, np.clip(m, 0, 1) * a)


# ------------------------------------------------------------------ jacket body
BODY = curve([  # row, half width, y at the zipper, back, centre
    [186, 31, 733, 786, 763], [190, 43, 726, 790, 763], [194, 53, 720, 793, 763], [199, 61, 713.5, 796, 763], [205, 65.5, 709, 799, 763], [213, 67, 705, 801, 763], [226, 68, 701.5, 805, 763],
    [236, 69.5, 696, 807.5, 763], [247, 71.5, 690, 810, 763], [262, 74.5, 686, 813.5, 763], [277, 77, 683, 817, 762], [292, 80, 680, 820, 762], [307, 82.5, 677, 822.5, 762], [323, 86, 675, 824, 761],
    [339, 90, 673, 825.5, 761], [355, 95, 671, 827, 760], [372, 99.5, 669.6, 828.5, 760], [390, 103.5, 668.5, 832.5, 759], [405, 107, 668, 837, 758], [418, 110.5, 667.8, 841.5, 758],
    [428, 112, 667.8, 841, 757], [436, 111.8, 668, 837, 757], [442, 110, 668.2, 833, 757], [447, 107, 668.6, 828, 757], [450.5, 103.6, 669.4, 824.5, 757], [453, 104, 669, 825.5, 757], [465, 104.4, 669, 825.5, 757],
    [474, 103.6, 669, 824.5, 757], [478, 101.5, 670, 822, 757]])
ZIP = curve([[186, 36], [200, 34], [212, 31.6], [225, 28.6], [236, 26], [248, 24.2], [300, 26], [350, 30], [400, 33], [450, 36], [478, 37.5]])
RIBS = np.array([-2.98, -2.78, -2.62, -2.35, -2.2, -1.98, -1.74, -1.62, -1.38, -1.12, -.96, -.72])
RIBS = np.r_[RIBS, -RIBS[::-1] + .04]


def body_section(q, u):
    front = 1 - sm(.02, .2, np.minimum(u, 1 - u))
    top = 1 - sm(186, 218, q)
    p = q + 20 * top * front
    hw, yz, yb, cy = BODY(p).T
    z = np.minimum(ZIP(p), hw * .93)
    yf = cy - (cy - yz) / np.sqrt(1 - (z / hw) ** 2)
    a0 = np.arcsin(z / hw)
    a = a0 + (2 * PI - 2 * a0) * u
    x, y = ring4(-hw, hw, yf, yb, a, 2.0, 2.3, yc=cy)
    w = np.where(a > PI, a - 2 * PI, a)
    g = 1.7 * np.sin(w * 15 + 1.4 * np.sin(w * 4)) * sm(405, 446, q) * (1 - sm(447, 450, q))
    d = np.min(np.abs(w[None] - RIBS[:, None]), 0) * hw
    g = g - 1.3 * np.exp(-(d / 1.8) ** 2) * sm(451, 455, q) * (1 - sm(474, 478, q))
    n = np.stack([x, y - cy], 1)
    n *= (g * sm(0, .04, u) * (1 - sm(.96, 1, u)) / np.linalg.norm(n, axis=1))[:, None]
    return np.stack([x + n[:, 0], y + n[:, 1] + 15 * top * front, p], 1)         # tucked under the collar


def jacket():
    rows = np.r_[np.linspace(186, 206, 9), np.linspace(212, 424, 28), np.linspace(429, 449, 8), np.linspace(450.5, 478, 8)]
    u = np.linspace(0, 1, 145)
    G = np.array([body_section(q, u) for q in rows])
    m = orient(grid(G), (0, 757, 330))
    return thicken(m, 1.8).weight(rig.jacket), G


CH_F = curve([[24, 290, 10.3], [30, 290.5, 10.5], [42, 294, 12], [52, 298, 13.3], [64, 305.5, 15.5], [76, 313, 17.5], [84, 317, 18.7], [92, 318, 18.8]])
CH_B = curve([[0, 291.5, 18], [23, 281, 17], [47, 270.7, 15.8], [60, 276.5, 17.5], [70, 282, 18], [80, 290, 18.4]])
PLACKET = curve([[230, 35.6], [280, 39], [320, 42], [350, 44], [390, 46.5], [430, 49], [478, 52]])
JK = Traced(180, 482)
JK.f.fold(F([(252, 225), (262, 226), (275, 227), (284, 231), (291, 238), (296, 247), (298.5, 252), (299.5, 244), (296, 236), (290, 228), (282, 222), (270, 219), (250, 219)]),
          F([(251, 224), (259, 224), (253.5, 248), (249.5, 268), (247, 280), (248.5, 250)]))
JK.f.fold(F([(266, 283), (269, 287), (267, 308), (264, 328), (260, 345), (259, 330), (262, 304)]), F([(262, 330), (260, 352), (257, 368), (256, 352)]), v=110)
JK.f.fold(F([(253.5, 409), (252, 422), (248.5, 436), (246, 446), (250.5, 452), (242, 452), (243.5, 437), (247.5, 420)]), F([(222.5, 431), (228, 432.5), (234, 441), (241, 452), (231, 452), (226, 442)]),
          F([(213, 438), (221, 445), (225, 452), (217, 452)]), F([(274, 446), (267, 447.5), (259, 451), (270, 451)]))
JK.s.fold([(690, 247), (704, 227), (711, 221), (718, 227), (727, 232), (725, 236.5), (712, 230), (703, 235)], [(724, 236), (731, 234), (729, 262), (727.5, 296), (723.5, 268)], [(722, 288), (728, 296), (729, 325), (727, 350), (723, 322)],
          [(689, 415), (694, 414), (697, 426), (698, 440), (703, 452), (697, 448), (690.5, 432)], [(684, 452), (688, 442), (693.5, 440), (698, 446), (700, 452)], [(713, 452), (720, 437), (727, 430.5), (733, 438), (738, 452)],
          [(824, 423), (825, 433), (816, 447), (807, 452), (813.5, 438)], [(841, 428), (833, 445), (824, 453), (823.5, 446)], [(746, 452), (756, 440), (764, 437), (770, 444), (772, 452)], [(781, 452), (787, 438), (792, 436), (796, 452)])
JK.b.fold(B([(1176, 200), (1213.5, 201), (1213.5, 209.5), (1193, 208), (1184, 204)]), B([(1150, 217), (1153, 216), (1155.5, 224), (1154, 234), (1148, 256), (1143, 282), (1144.5, 250), (1147, 228)]),
          B([(1170, 242), (1170.5, 252), (1167.5, 275), (1161.5, 300), (1152, 326), (1143, 347), (1129, 383), (1112, 406), (1118, 385), (1130, 362), (1146, 336), (1153.5, 311), (1160, 284), (1164, 262)]),
          B([(1163, 375), (1160, 390), (1154, 408), (1149.5, 428), (1150, 440), (1152, 446), (1147, 436), (1145, 420), (1148.5, 402), (1155, 388)]), B([(1125, 431), (1128, 429), (1134, 437), (1146, 453), (1134, 453), (1127, 442)]),
          B([(1162, 453), (1167, 442), (1173, 437.5), (1180, 442), (1191, 453)]), B([(1190, 420), (1194, 418.5), (1201, 426), (1206, 440), (1209, 454), (1203, 452), (1194, 437)]), B([(1111, 437), (1118, 443), (1125, 451), (1113, 451)]))
JK.b.fold(B([(1211.5, 226), (1213.5, 230), (1213.5, 330), (1212, 300)]), v=150)
JK.b.line(B([(1177, 201), (1184, 207), (1196, 213), (1215, 217.5)]), w=1.3, taper=(.1, .8))
JK.f.fold(F([(292, 200), (300, 200), (300, 214), (292, 230)]), v=120)
JK.done()


def jacket_paint(q):
    ax = np.abs(q.x)
    w = sm(-.35, .35, q.ny)[..., None]
    c_, h = np.moveaxis(CH_F(ax) * (1 - w) + CH_B(ax) * w, -1, 0)
    d = np.abs(q.p - c_) - h
    white = 1 - sm(-.35, .35, d)
    front = q.ny < 0
    # Slanted pocket welt
    n = np.array([55.3, -34.3]) / 65.07
    s, t = (ax - 83.6) * -n[1] + (q.p - 381.5) * n[0], (ax - 83.6) * n[0] + (q.p - 381.5) * n[1]
    pk = np.maximum(np.abs(s) - 32.5, np.abs(t) - 5.6)
    pocket = (1 - sm(-.35, .35, pk)) * front
    white = np.maximum(white, pocket)
    shade = JK(q, 'shade')
    c = mix(flat(q, LILAC), WHITE, white)
    c = mix(c, mix(np.broadcast_to(LILAC_SH, c.shape), WHITE_SH, white), shade)
    c = mix(c, WHITE_SH, band(s, -33, -30.4, .3) * pocket)
    # Ribbed hem
    a = np.arctan2(q.x, 757 - q.y)
    r = np.min(np.abs(a[..., None] - RIBS), -1) * 104
    hem = sm(450.5, 453, q.p)
    c = mix(c, LILAC_SH, hem * (1 - sm(.6, 2.4, r)) * .8)
    line = np.maximum.reduce([band(d, -.35, .35, .3), band(pk, -.4, .4, .3) * front, band(q.p, 450.2, 451.2, .35),
                              band(ax - PLACKET(q.p), -.35, .35, .3) * (q.p > 228) * front * .8, hem * (1 - sm(.2, .8, r)) * .45,
                              band(q.x, -.4, .4, .3) * ~front * (q.p > 309.5) * (q.p < 451) * .8, JK(q, 'ink') * .7])
    return ink(c, line)


# ------------------------------------------------------------------ sleeves
_st = np.array([  # outer x, row, inner x, row, front, back
    [46, 191.5, 48, 258, 742, 790], [66, 199, 60, 262, 736, 794], [82, 209, 72, 292, 729, 797], [98, 232, 81, 312, 727, 800], [116, 259, 88, 334, 727, 804], [136, 291, 95, 356, 729, 806], [156, 322, 103, 372, 731, 812],
    [174, 348, 116, 389, 728, 817], [190, 371, 125, 408, 725.5, 821], [206, 389.5, 144, 420, 729, 818], [217, 401, 160, 436, 734, 813.5], [221.5, 410, 173, 443.8, 742, 812], [218.6, 416.6, 183, 445.6, 750.5, 802],
    [220.5, 419.5, 185.4, 447.6, 750.5, 801.6], [225.5, 427, 191.6, 454.6, 751.4, 801], [229.4, 432.6, 196, 460, 752.4, 800.4], [229, 435.4, 197.6, 461.4, 754, 799]])
_dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff((_st[:, :2] + _st[:, 2:4]) / 2, axis=0), axis=1))]
SLEEVE = curve(np.c_[_dist, _st])
CUFF = _dist[12]


def sleeve_ring(t, a):
    xo, po, xi, pi_, yf, yb = SLEEVE(t)
    s, c = np.sin(a), np.cos(a)
    e = 2 / 2.2
    u, v = np.sign(s) * np.abs(s) ** e, np.sign(c) * np.abs(c) ** e
    k = 1 + (-.018 * (np.cos(a * 19) > .55)) * (t > CUFF + 1)
    return np.stack([(xo + xi) / 2 + (xo - xi) / 2 * u * k, (yf + yb) / 2 - (yb - yf) / 2 * v * k, (po + pi_) / 2 + (po - pi_) / 2 * u * k], 1)


def sleeve():
    a = np.arange(76) * 2 * PI / 76
    T = np.r_[np.linspace(0, _dist[11] - 4, 40), np.linspace(_dist[11] - 1, CUFF, 5), np.linspace(CUFF + 1.4, _dist[-1], 9)]
    G = np.array([sleeve_ring(t, a) for t in T])
    c = G[-1].mean(0)
    inside = [c + (G[-1] - c) * k + d * -rig.ARM for k, d in ((.93, -.4), (.86, 1), (.8, 12))]
    m = grid(np.concatenate([G, inside]), True)
    return orient(m, np.repeat(np.concatenate([G, inside]).mean(1), 76, 0)).weight(rig.arm), np.concatenate([G, inside])


SL = Traced(190, 470, w=240)
_strip = [(240, 235), (225, 260), (211, 283), (200, 300), (190, 316), (180, 333), (170, 348), (160, 358), (150, 370), (143, 382), (135, 392), (125, 398), (119, 403), (117, 410), (116.5, 422)]
_soft = [(127, 432), (138, 421), (155, 406), (172, 390), (183, 375), (193, 357), (201, 340), (206, 325), (212, 307), (220, 291)]
WH = Traced(190, 470, w=240)
WH.f.fold(F(_strip + _soft), F([(240, 235), (225, 260), (211, 283), (222, 293), (233, 305), (241, 318), (250, 300), (250, 278), (241, 250), (239.5, 236)]))
_bst = [(1131, 238), (1118, 260), (1104, 283), (1090, 305), (1080, 320), (1070, 337), (1061, 350), (1048, 362), (1041, 372), (1035, 385), (1028, 393), (1018, 399), (1012, 406), (1010.5, 414), (1010.5, 424)]
_bso = [(1022, 434), (1030, 420), (1040, 406), (1055, 390), (1070, 373), (1083, 357), (1093, 340), (1100, 325), (1107, 310), (1115, 294)]
WH.b.fold(B(_bst + _bso), B([(1131, 238), (1118, 260), (1104, 283), (1120, 297), (1137, 317), (1145, 300), (1145, 284), (1135, 252), (1131, 240)]))
WH.s.fold([(762, 190), (774, 190), (778, 225), (781, 250), (785, 285), (790, 315), (796, 340), (798, 360), (798, 380), (804, 394), (801, 410), (797, 424), (786, 424), (784, 395), (780, 360), (774, 330), (768, 300), (764, 270), (760, 240), (757, 210)])
SL.f.line(F(_strip), F([(211, 283), (222, 293), (233, 305), (241, 318)]), F([(239, 226), (240.5, 250), (244, 264), (249, 282)]), w=.85)
SL.b.line(B(_bst), B([(1104, 283), (1120, 297), (1137, 317)]), B([(1131, 226), (1135, 250), (1138, 266), (1142.5, 286)]), w=.85)
SL.s.line([(774, 190), (778, 225), (781, 250), (785, 285), (790, 315), (796, 340), (798, 360), (798, 380), (804, 394), (801, 410), (797, 424)], w=.85)
SL.f.fold(F([(235, 300), (241, 318), (237, 340), (229, 362), (204, 396), (202.5, 375), (205, 332), (209, 310), (208, 340), (209, 369), (222, 355), (231, 338), (233.5, 318)]),
          F([(156, 407), (175, 410), (198, 408), (190, 418), (170, 427), (166, 436), (161, 440), (162, 426), (160, 415)]), F([(121, 415), (128, 413.6), (138, 420), (146.5, 431), (143, 434), (132, 428), (127, 422)]))
SL.f.fold(F([(209, 294), (209.5, 312), (204, 336), (196, 354), (198, 330), (203, 310)]), F([(128, 403), (145, 403.4), (162, 408), (150, 410), (138, 407)]), F([(236.5, 246), (238, 252), (236, 276), (235, 300), (232.5, 300), (234, 272)]), v=120)
SL.b.fold(B([(1117, 290), (1117, 312), (1115, 336), (1115, 358), (1124, 344), (1133, 330), (1130, 352), (1118, 372), (1109, 385), (1108, 360), (1111, 330)]), B([(1099, 310), (1099, 336), (1097, 362), (1096.5, 392), (1093, 402), (1093.6, 362), (1095, 334)]),
          B([(1016, 412), (1030, 408), (1050, 411), (1065, 424), (1058, 437), (1051, 441), (1056, 426), (1046, 415.6), (1030, 412.6)]), B([(1024, 421), (1032, 425.6), (1040.5, 434), (1030, 433.6), (1024, 428)]))
SL.s.fold([(782, 209), (787, 215), (791, 240), (797, 260), (801, 282), (795, 262), (788, 238)], [(761, 379), (750, 391), (744, 405), (739.5, 414), (740.6, 404), (746, 390), (753, 382)], [(799, 367), (808, 378), (814, 391), (810, 393), (804, 383)],
          [(764, 403), (756, 415), (751, 422), (749, 430), (757, 420), (764, 412)], [(731, 240), (728, 262), (727, 290), (731, 270)])
SL.done()
for _s in (WH.f, WH.b, WH.s):
    _s.done(.12)


def sleeve_paint(q):
    cuff = sm(.0, 1.0, ((np.stack([q.x, q.p], -1) - [200.8, 431.1]) @ np.array([.63, .777])))
    w = np.clip(WH(q, 'shade', q.x), 0, 1)
    c = mix(flat(q, LILAC), WHITE, sm(.4, .6, w) * (1 - cuff))
    sh = SL(q, 'shade', q.x) * (1 - cuff)
    c = mix(c, mix(np.broadcast_to(LILAC_SH, c.shape), WHITE_SH, w), sh)
    rib = np.cos(q.u * 2 * PI * 19)
    c = mix(c, LILAC_SH, sm(.35, .8, rib) * cuff * .75)
    inside = sm(.955, .965, q.v)
    c = ink(c, np.maximum(SL(q, 'ink', q.x) * (1 - cuff), band(rib, .3, .42, .06) * cuff * .35))
    c = ink(c, band(cuff, .3, .7, .2) * .6)
    return mix(c, INNER, inside)


def ruffle():
    """A gathered strip along the outside of the arm. Its free edge winds from the front of
    the sleeve over to the back and leans down the arm, so every view shows rounded flounces."""
    waves, n, k = 7.6, 300, 8
    s = np.linspace(0, 1, n)
    T = _dist[1] + 5 + (_dist[11] - _dist[1] - 6) * s
    base = np.array([sleeve_ring(t, np.radians([77 + 12 * k]))[0] for t, k in zip(T, s)])
    tan = np.gradient(base, axis=0)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True)
    side = np.array([0, 1, 0]) - tan * tan[:, 1:2]
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    out = np.cross(tan, side)
    out *= np.sign(out[:, :1])
    ph = 2 * PI * (waves * s + .1 + .03 * np.sin(2 * PI * 1.7 * s))
    size = (.94 + .12 * np.cos(ph / 2 + .9)) * sm(-.04, .06, s) * (1 - .3 * sm(.94, 1, s))
    step = np.linalg.norm(base[-1] - base[0]) / waves / (2 * PI)
    up = (11.4 + 7.4 * np.cos(ph)) * size
    swing = (-1 + 14 * np.cos(ph - .2)) * size
    lean = -1.05 * step * np.sin(ph - 1.5) * size
    P = [base + out * (.3 + up * v ** .9)[:, None] + side * (swing * v ** 1.15)[:, None] + tan * (lean * v)[:, None] for v in np.linspace(0, 1, k)]
    G = np.array(P).transpose(1, 0, 2)
    return thicken(grid(G), .9).weight(rig.arm), G


def ruffle_paint(q):
    c = mix(flat(q, hexc('f3ecf7')), hexc('d8cbe5'), (1 - sm(.05, .55, q.u)) * .8)
    return mix(c, hexc('fbf8fd'), sm(.9, .96, q.u) * .6)


# ------------------------------------------------------------------ collar and zipper
FOLD = [(0, 795, 174), (13, 794.4, 173.8), (25, 793, 173.8), (32.4, 787, 174.8), (34, 777, 177.4), (34.4, 765, 180.6), (34, 752, 185), (33.4, 740, 190.4), (32, 725, 199.4), (30.8, 712, 209.4), (29.6, 703, 221), (27, 697, 235), (24.8, 690, 247.4)]
EDGE = [(0, 806, 203), (14, 805.4, 202.6), (28, 804, 201.4), (46, 799, 199.6), (58, 791, 198), (65, 781, 196.8), (67.5, 772, 196.8), (71, 762, 199.6), (75, 752, 205), (79, 741, 213), (81.4, 733, 221), (81.4, 726.4, 226)]
LAPEL = [(81.4, 726.4, 226), (72, 721.6, 226), (60, 714.6, 223), (50, 709.6, 221), (43, 705.6, 222.4), (37, 701.6, 227), (31, 696.6, 234), (27, 691.6, 241.4), (24.4, 687.4, 248.6)]


def collar():
    n1, n2 = 44, 30
    tip = .62
    A = spline(FOLD, 400)
    s = np.r_[np.linspace(0, tip, n1), np.linspace(tip, 1, n2)[1:]]
    A = np.stack([np.interp(s, np.linspace(0, 1, 400), A[:, i]) for i in range(3)], 1)
    E = np.r_[spline(EDGE, n1), spline(LAPEL, n2)[1:]]
    mid = (A + E) / 2 - [0, 763, 238]
    nrm = mid / np.linalg.norm(mid, axis=1, keepdims=True)
    G = []
    stand = 25 * (1 - sm(.45, .93, s)) + 1.2
    inw = np.stack([-A[:, 0], 763 - A[:, 1], np.zeros(len(A))], 1)
    inw /= np.linalg.norm(inw, axis=1, keepdims=True)
    for v in (1, .66, .36, .16):                       # inner stand, down inside the neck
        G.append(A + inw * (1.0 + 1.6 * v) + np.array([0, 0, 1]) * (stand * v)[:, None])
    for v in (0, .06, .16, .3, .46, .62, .78, .9, 1):
        G.append(A + (E - A) * v + nrm * ((1.4 + 5.4 * sm(.12, .3, s) * (1 - .62 * sm(.5, .72, s))) * (1 - .9 * sm(.84, 1, s)) * np.sin(PI * v ** .82))[:, None])
    H = np.array(G).transpose(1, 0, 2)                  # rows run along the collar
    H = np.concatenate([(H * [-1, 1, 1])[:0:-1], H])
    m = grid(H)
    nn = normals(m)
    k = (len(H) // 2) * H.shape[1] + 9                  # outer leaf at the back should face back
    if nn[k, 1] < 0:
        m.flipped()
    L = spline(LAPEL, 60)
    return thicken(m, 1.7).weight(collar_w), H, L


def collar_w(V):
    """Moves with the shoulders of the jacket underneath it."""
    return rig.jacket(np.c_[V[:, 0], V[:, 1], np.maximum(V[:, 2], 199)])


CO = Sheet(-90, 160, 90, 260, 8)
CO.line([(39, 209), (33, 215), (28, 223)], [(-39, 209), (-33, 215), (-28, 223)], w=1, taper=(.4, .1)).done()


def collar_paint(q):
    """v runs along the collar, u from the inner stand (0) over the fold to the outer edge (1)."""
    s = np.abs(q.v * 2 - 1)
    out = (q.u - 4 / 12) / (8 / 12)
    leaf = sm(-.02, .02, out)
    c = mix(flat(q, INNER), LILAC, leaf)
    k = np.interp(out, np.arange(9) / 8, [0, .06, .16, .3, .46, .62, .78, .9, 1])
    lap = sm(.6, .66, s)
    at = np.where(s < .63, .82, np.interp(s, [.63, .72, .86, 1], [.82, .7, .62, .5]))
    c = mix(c, hexc('e0d5f0'), sm(at + .02, at + .05, k) * leaf * (1 - lap) * .7)
    line = band(k, at, at + .018, .012) * leaf * .5 * (s < .93)
    line = np.maximum(line, CO(q.x, q.p, 'ink') * (q.y < 735) * leaf * .7)
    return ink(c, line)


def zipper(lapel):
    """White tape with teeth, from the collar tip down each front edge."""
    rows = np.linspace(253, 478, 60)
    body = np.array([[ZIP(p) + 1.6, BODY(p)[1] - .5, p] for p in rows])
    P = np.concatenate([lapel * 1.0 + [0, -.4, .6], body])
    P = spline(P[::3], 190)
    s = np.linspace(0, 1, len(P))
    k = sm(.1, .25, s)[:, None]
    ref = np.array([.1, -.55, -.85]) * (1 - k) + np.array([.12, -1, 0]) * k
    m = tube(P, ref, 2.5, 1.0, 12, True, .6)
    G = m.grid
    # Pull tab on her left
    y = BODY(470)[1] - 1.8
    sl = tube([(38.4, y, 464.5), (38.5, y - .5, 468), (38.8, y - .5, 473), (39.2, y, 477.4)], (0, -1, 0), [2.4, 3.6, 3.2, 1.9], [1.6, 2.2, 2, 1.4], 12)
    b = np.linspace(0, 2 * PI, 33)[:-1]
    ring = torus(np.stack([39.4 + 5.6 * np.cos(b), np.full(32, y - .2), 485.6 + 6.2 * np.sin(b)], 1), 1.45, 10)
    w = lambda V: rig.jacket(V)
    return both(m.weight(w)), G, join([sl, ring]).weight(w)


def zipper_paint(q):
    a = np.sin(q.u * 2 * PI) * np.where(q.v < .255, -1, 1)     # the lapel is folded over
    n = 74
    tooth = band((q.v * n) % 1, .12, .6, .08)
    c = flat(q, hexc('f6f2f6'))
    d = sm(.45, .6, -a) * (1 - sm(.93, .99, -a))
    return mix(c, hexc('7b7282'), d * tooth * .85)


# ------------------------------------------------------------------ shirt
SHIRT = curve([[182, 30, 738, 785, 762], [186, 34.5, 733.4, 787, 762], [192, 42.5, 727.5, 788, 762], [200, 50.5, 721.5, 790, 762], [212, 56.5, 714, 791, 762], [230, 60, 705, 792, 762], [260, 62.5, 696.5, 793, 762], [300, 63.5, 691.5, 793, 762],
               [350, 64, 689.5, 793, 762], [400, 66, 688.5, 794, 762], [440, 68, 688, 795, 762], [463, 69, 688.5, 796, 762]])
SHF = Sheet(-60, 180, 60, 470, 8)
S_ = lambda *P: [[(x - 324, p) for x, p in q] for q in P]
SHF.fold(*S_([(301, 203), (306, 204), (318, 216), (327.5, 229.5), (321, 228), (311, 218)], [(347, 203), (351, 205), (343.5, 213), (334, 221.5), (338, 213.5)],
             [(326, 254), (329, 275), (328.5, 298), (323, 316), (314, 330), (305, 347), (297, 365), (295, 352), (301, 344), (309, 328), (316, 310), (321, 290), (324, 270)],
             [(347, 325), (344, 338), (337, 352), (324, 372), (309, 389), (290, 404), (291, 391), (305, 378), (321, 360), (333, 344), (341, 330)], [(355, 358), (356, 412), (350, 409), (343, 401), (337.5, 390), (341, 380), (348, 368)],
             [(288, 413), (304, 405), (316, 402), (326, 403), (336, 411), (342.5, 419), (338, 421.5), (328, 423), (314, 421), (298, 418)], [(293, 436), (310, 437), (330, 432), (352, 427), (360, 428), (356, 433), (338, 439), (322, 442.5), (306, 440.5)])).done()


def neckline(x):
    return 200 - 16.6 * (np.minimum(np.abs(x), 31) / 31) ** 2.1


def shirt():
    a = np.arange(80) * 2 * PI / 80
    G = []
    for k in np.r_[np.linspace(0, .06, 4), np.linspace(.1, 1, 34)]:
        x = SHIRT(186)[0] * np.sin(a)
        for _ in range(3):
            top = np.where(np.cos(a) > 0, neckline(x), 183.4 + 4 * -np.cos(a))
            p = top + (462 - top) * k
            x, y = ring4(-(t := SHIRT(p))[:, 0], t[:, 0], t[:, 1], t[:, 2], a, 2.15, yc=762)
        G.append(np.stack([x, y - 1.2 * np.exp(-((k * 60 - .5) / 1.6) ** 2) * np.cos(a), p], 1))
    G = np.array(G)
    return thicken(orient(grid(G, True), (0, 762, 330)), 1.5).weight(rig.torso), G


def shirt_paint(q):
    f = sm(.1, .3, -q.ny)
    c = mix(flat(q, hexc('f5eff7')), hexc('dacfe5'), SHF(q.x, q.p) * f * .95)
    c = mix(c, hexc('dacfe5'), sm(26, 44, np.abs(q.x)) * f * .5)
    n = q.p - neckline(q.x)
    return ink(c, np.maximum(band(n, 8.2, 8.8, .3) * .6 * f, band(q.p, 450.6, 451.1, .3) * .4))


# ------------------------------------------------------------------ shorts
A_VENT = np.radians(56)


def shorts_ring(p, a):
    xo = np.interp(p, [436, 462, 476, 490, 505, 516, 533], [88, 92, 95.5, 98.6, 101.2, 102.4, 103.2])
    xi = np.interp(p, [436, 478, 484, 533], [.2, .2, .7, 1.6])
    yf, yb = np.interp(p, [436, 462, 476, 533], [714, 705, 686.8, 686.4]), np.interp(p, [436, 462, 476, 533], [804, 808, 811.6, 811])
    s, c = np.sin(a), np.cos(a)
    n = np.where(s > 0, np.where(c > 0, 1.62, 2.5), 5.0)
    xc, yc = 46, 763
    x = xc + np.where(s > 0, xo - xc, xc - xi) * np.sign(s) * np.abs(s) ** (2 / n)
    return x, yc + np.where(c > 0, yf - yc, yb - yc) * np.abs(c) ** (2 / n)


def _hem(a):
    """Row of the hem at each angle: a rounded vent at the side and rounded inner corners."""
    e = np.abs((a - A_VENT + PI) % (2 * PI) - PI) * 62
    front = (a > A_VENT) & (a < A_VENT + PI)
    base = np.where(front, np.interp(e, [0, 60, 110], [526.4, 527.4, 532]), np.interp(e, [0, 18, 60], [524.6, 528.6, 532.4]))
    corner = 13.5 * (1 - np.sqrt(np.clip(1 - np.clip(1 - e / 15, 0, 1) ** 2, 0, 1)))
    return base - corner - 6 * np.exp(-e / 1.6)


def shorts():
    a = np.arange(80) * 2 * PI / 80 + np.radians(1)
    a = np.sort(np.r_[a, A_VENT + np.radians([-1.2, 0, 1.2])])
    h = _hem(a)
    G = np.array([np.stack([*np.array([shorts_ring(p, a[i:i + 1]) for i, p in enumerate(436 + (h - 436) * k)])[..., 0].T, 436 + (h - 436) * k], 1) for k in np.linspace(0, 1, 18)])
    m = thicken(orient(grid(G, True), (50, 757, 490)), 1.5)
    return m.weight(rig.shorts), G


def _piping():
    a = np.linspace(0, 2 * PI, 1500)
    h = _hem(a)
    L = lambda ang: ang * 62                                # rough arc length around the leg
    pts = np.c_[L(a), h]
    v = np.linspace(436, _hem(np.array([A_VENT]))[0], 260)
    return cKDTree(np.r_[pts, np.c_[np.full(260, L(A_VENT)), v]]), L


_TREE, _L = _piping()
SO = Traced(440, 540, w=112, y=(675, 825))
SO.f.fold(F([(306, 459), (324, 459), (324, 478), (316, 473)]), F([(320.5, 480), (318, 495), (314, 512), (313.6, 536), (325, 536), (325, 500)]), F([(289, 500), (300, 493), (312, 486), (322, 478.6), (313, 487), (301, 494.6)]))
SO.b.fold(B([(1200, 480), (1202, 500), (1204, 512), (1202, 536), (1215, 536), (1215, 480)]), B([(1148, 481), (1156, 486), (1168, 497), (1159, 491)]))
SO.done()


def shorts_paint(q):
    a = q.u * 2 * PI + np.radians(1)
    d, _ = _TREE.query(np.stack([_L(a), q.p], -1).reshape(-1, 2).astype(np.float32), workers=-1)
    d = d.reshape(q.p.shape)
    sh = np.maximum(SO(q, 'shade'), (1 - sm(480, 483, q.p)) * .9)
    pipe = 1 - sm(6.2, 6.8, d)
    c = mix(flat(q, LILAC), WHITE, pipe)
    c = mix(c, mix(np.broadcast_to(LILAC_SH, c.shape), WHITE_SH, pipe), sh)
    seam = band(_L(a) - _L(A_VENT), -.35, .35, .3) * (q.p < 512)
    return ink(c, np.maximum(band(d, 6.4, 7.1, .3), seam))
