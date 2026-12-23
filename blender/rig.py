"""Joint positions and the skin-weight functions that go with them."""
import numpy as np

from geo import sm

J = lambda *v: np.array(v, float)

# Joints of her left side, in sheet units (x, y, p)
SHO, ELB, WRI = J(58, 767, 216), J(136, 769, 332), J(213.5, 776.5, 447)
HIP, KNEE, ANK, BALL, TOE = J(47, 751, 488), J(53, 750, 655), J(70, 770, 930), J(70, 697, 985), J(70, 664, 988)
TIE = J(62, 799.5, 51)
unit = lambda v: v / np.linalg.norm(v)
ARM = unit(WRI - SHO)                                     # along the arm
OUT = unit(J(-ARM[2], 0, ARM[0]) * -1)                    # up and away from the body
if OUT[0] < 0:
    OUT = -OUT
HAND = unit(J(53, 6.5, 62))                               # wrist to middle fingertip
HOUT = unit(np.cross(J(0, 1, 0), HAND))                   # back of the hand
if HOUT[0] < 0:
    HOUT = -HOUT

TORSO = ['Hips', 'Spine', 'Chest', 'UpperChest', 'Neck', 'Head']
CUTS = [(450, 24), (380, 28), (298, 32), (186, 9), (156, 7)]


def only(name):
    return lambda V: {name: np.ones(len(V))}


def blend(a, b, t):
    z = np.zeros(1)
    return {k: a.get(k, z) * (1 - t) + b.get(k, z) * t for k in set(a) | set(b)}


def torso(V):
    p = V[:, 2]
    up = [np.ones(len(p))] + [1 - sm(c - w, c + w, p) for c, w in CUTS] + [np.zeros(len(p))]
    return {n: up[i] - up[i + 1] for i, n in enumerate(TORSO)}


T_ELB, T_WRI = (ELB - SHO) @ ARM, (WRI - SHO) @ ARM


def arm(V):
    """Sleeve: fades from the shoulder girdle into the upper arm, elbow and wrist."""
    t = (V - SHO) @ ARM
    e = sm(T_ELB - 26, T_ELB + 26, t)
    h = sm(T_WRI - 2, T_WRI + 12, t)
    limb = {'LeftUpperArm': 1 - e, 'LeftLowerArm': e * (1 - h), 'LeftHand': e * h}
    body = blend(torso(V), {'LeftShoulder': np.ones(len(V))}, .5)
    # The armhole is nearly vertical, so blend across x at the top and along the arm below
    k = sm(-30, 34, t) * sm(52, 84, V[:, 0] + .22 * np.maximum(V[:, 2] - 250, 0))
    return blend(body, limb, k)


def jacket(V):
    w = torso(V)
    x = np.abs(V[:, 0])
    k = sm(44, 92, x) * (1 - sm(235, 335, V[:, 2])) * .8
    for side, m in (('Left', V[:, 0] > 0), ('Right', V[:, 0] <= 0)):
        w = blend(w, {side + 'UpperArm': np.full(len(V), .5), side + 'Shoulder': np.full(len(V), .5)}, k * m)
    return w


def leg(V):
    p, y = V[:, 2], V[:, 1]
    h, k, a = sm(455, 535, p), sm(630, 680, p), sm(900, 934, p)
    toe = a * (1 - sm(684, 706, y))
    return {'Hips': 1 - h, 'LeftUpperLeg': h * (1 - k), 'LeftLowerLeg': h * k * (1 - a),
            'LeftFoot': h * k * (a - toe), 'LeftToes': h * k * toe}


def shoe(V):
    toe = 1 - sm(684, 708, V[:, 1])
    s = .3 * (1 - sm(896, 915, V[:, 2]))
    return {'LeftLowerLeg': s, 'LeftFoot': (1 - toe) * (1 - s), 'LeftToes': toe * (1 - s)}


def warmer(V):
    f = .45 * sm(880, 932, V[:, 2])
    return {'LeftLowerLeg': 1 - f, 'LeftFoot': f}


def shorts(V):
    h = sm(448, 520, V[:, 2])
    return {'Hips': 1 - h, 'LeftUpperLeg': h}


# ------------------------------------------------------------------ hands
def _hand():
    """Finger joints. Lengths and spacing are measured from the side view."""
    y, i = J(0, 1, 0), -HOUT
    F = {}
    for name, b, tip, r in (('Index', -10.6, -8.6, 4.15), ('Middle', -.7, .7, 4.1), ('Ring', 9.0, 9.0, 3.85), ('Little', 17.4, 17.2, 3.35)):
        L = dict(Index=(23, 16, 13.5), Middle=(24.5, 17.5, 14.5), Ring=(23, 16.5, 13.5), Little=(18, 13, 11))[name]
        k = 28 if name != 'Little' else 25.5
        base = WRI + HAND * k + y * b
        s = (tip - b) / sum(L)
        P = [base]
        for n, l in enumerate(L):
            P.append(P[-1] + unit(HAND + y * s + i * (.0 + .06 * n)) * l)
        F[name] = (np.array(P), r)
    base = WRI + HAND * 8 - y * 12.5 + i * 4
    P = [base]
    for l, d in ((15, J(-.12, -.34, 0) + i * .34), (13, J(-.1, -.2, 0) + i * .30), (11.5, J(-.05, -.06, 0) + i * .22)):
        P.append(P[-1] + unit(HAND + d) * l)
    F['Thumb'] = (np.array(P), 4.7)
    return F


FINGERS = _hand()


def hand(V):
    segs = {'LeftHand': (WRI - HAND * 2, WRI + HAND * 26)}
    for n, (P, _) in FINGERS.items():
        for i in range(3):
            segs[f'Left{n}{i + 1}'] = (P[i], P[i + 1])
    D = []
    for a, b in segs.values():
        t = np.clip(((V - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
        D.append(np.linalg.norm(V - (a + (b - a) * t[:, None]), axis=1))
    D = np.array(D)
    D[0] = np.maximum(D[0] - 11, .4)
    w = 1 / np.maximum(D, .6) ** 5
    w /= w.sum(0)
    w[w < .04] = 0
    w /= w.sum(0)
    k = 1 - sm(-8, 5, (V - WRI) @ HAND)
    return blend(dict(zip(segs, w)), {'LeftLowerArm': np.ones(len(V))}, k)


# ------------------------------------------------------------------ skeleton
def skeleton():
    """name: (head, tail, parent)"""
    B = {'Hips': (J(0, 757, 475), J(0, 758, 440), None),
         'Spine': (J(0, 758, 440), J(0, 760, 380), 'Hips'),
         'Chest': (J(0, 760, 380), J(0, 762, 298), 'Spine'),
         'UpperChest': (J(0, 762, 298), J(0, 763, 188), 'Chest'),
         'Neck': (J(0, 763, 188), J(0, 759, 156), 'UpperChest'),
         'Head': (J(0, 759, 156), J(0, 762, 10), 'Neck'),
         'HairBack': (J(0, 834, 84), J(0, 830, 156), 'Head')}
    L = {'LeftShoulder': (J(14, 764, 200), SHO, 'UpperChest'),
         'LeftUpperArm': (SHO, ELB, 'LeftShoulder'),
         'LeftLowerArm': (ELB, WRI, 'LeftUpperArm'),
         'LeftHand': (WRI, WRI + HAND * 27, 'LeftLowerArm')}
    for n, (P, _) in FINGERS.items():
        for i in range(3):
            L[f'Left{n}{i + 1}'] = (P[i], P[i + 1], f'Left{n}{i}' if i else 'LeftHand')
    L.update({'LeftUpperLeg': (HIP, KNEE, 'Hips'), 'LeftLowerLeg': (KNEE, ANK, 'LeftUpperLeg'),
              'LeftFoot': (ANK, BALL, 'LeftLowerLeg'), 'LeftToes': (BALL, TOE, 'LeftFoot'),
              'LeftHairTail': (TIE, J(83, 822, 70), 'Head'),
              'LeftHairTailTip': (J(83, 822, 70), J(84, 818, 104), 'LeftHairTail'),
              'LeftHairSide': (J(47, 738, 92), J(37, 727, 166), 'Head'),
              'LeftHairBack': (J(62, 792, 84), J(56, 790, 156), 'Head')})
    m = J(-1, 1, 1)
    for k, (a, b, par) in L.items():
        B[k] = (a, b, par)
        B[k.replace('Left', 'Right')] = (a * m, b * m, par.replace('Left', 'Right'))
    return B
