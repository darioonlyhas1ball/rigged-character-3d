"""Animation clips, keyed from code. Rotations are given in character axes."""
import math

import bpy
import numpy as np
from mathutils import Matrix, Vector

from geo import to_world

FPS = 30


class Pose:
    """Rotations are given in character axes (X = her left, Y = back, Z = up)."""

    def __init__(self, rig):
        self.rig = rig
        for b in rig.pose.bones:
            b.rotation_mode = 'QUATERNION'

    def key(self, frame, rots, hips=(0, 0, 0)):
        for b in self.rig.pose.bones:
            R = b.bone.matrix_local.to_3x3()
            Q = Matrix.Identity(3)
            for ax, deg in rots.get(b.name, ()):
                Q = Matrix.Rotation(math.radians(deg), 3, Vector(ax) if not isinstance(ax, str) else ax) @ Q
            q = (R.inverted() @ Q @ R).to_quaternion()
            if q.dot(b.rotation_quaternion) < 0:
                q.negate()
            b.rotation_quaternion = q
            b.keyframe_insert('rotation_quaternion', frame=frame)
            if b.name == 'Hips':
                b.location = R.inverted() @ Vector(hips)
                b.keyframe_insert('location', frame=frame)


    def ground(self, centre):
        """Hip offset that puts the lower sole on the floor (and keeps the feet centred)."""
        bpy.context.view_layer.update()
        low, mid = 9, 0
        for side, m in (('Left', 1), ('Right', -1)):
            for bone, pts in (('Foot', ((806, 1002), (720, 1003))), ('Toes', ((662, 1000), (690, 1002)))):
                b = self.rig.pose.bones[side + bone]
                M = b.matrix @ b.bone.matrix_local.inverted()
                for y, p in pts:
                    low = min(low, (M @ Vector(to_world((71 * m, y, p)))).z)
                if bone == 'Foot':
                    mid += (M @ Vector(to_world((71 * m, 735, 1003)))).x / 2
        return (-mid if centre else 0, 0, -low)


def both(name, ax, deg):
    """Mirror a rotation: X turns keep their sign, Y and Z turns flip."""
    s = 1 if ax == 'X' else -1
    return {'Left' + name: [(ax, deg)], 'Right' + name: [(ax, deg * s)]}


def merge(*ds):
    o = {}
    for d in ds:
        for k, v in d.items():
            o[k] = o.get(k, []) + v
    return o


def curl(side, deg, names=('Index', 'Middle', 'Ring', 'Little')):
    """Close fingers towards the palm: rotate about the hand's front-back axis."""
    s = 1 if side == 'Left' else -1
    return {f'{side}{n}{i}': [('Y', s * deg)] for n in names for i in (1, 2, 3)}


def relaxed(drop=20):
    """Arms lowered from the A-pose."""
    return merge(both('UpperArm', 'Y', drop), both('LowerArm', 'X', -10), curl('Left', 9), curl('Right', 9))


def animate(rig):
    pose = Pose(rig)
    rig.animation_data_create()
    S = math.sin

    def action(name, frames, fn, step):
        a = bpy.data.actions.new(name)
        a.use_fake_user = True
        rig.animation_data.action = a
        for f in range(0, frames + 1, step):
            r, h = fn(f / frames * 2 * math.pi)
            pose.key(f, r, h)
            pose.key(f, r, np.add(h, pose.ground(name != 'Walk')))

    def idle(t):
        b = S(t * 2)
        return merge(relaxed(17), {
            'Hips': [('Y', 1.2 * S(t))], 'Spine': [('X', .8 * b), ('Y', -1.5 * S(t))], 'UpperChest': [('X', -1.2 * b)],
            'Neck': [('X', .8 * b)], 'Head': [('Y', 2.5 * S(t + .5)), ('Z', 4 * S(t))],
            'LeftUpperLeg': [('Y', -.7 * S(t))], 'RightUpperLeg': [('Y', -.7 * S(t))]},
            both('UpperArm', 'Y', -1.2 * b)), (0, 0, 0)

    def wave(t):
        k = math.sin(t / 2) ** .45 if 0 < t < 2 * math.pi - 1e-6 else 0
        w = S(t * 5) * k
        r = merge(both('UpperArm', 'Y', 17), both('LowerArm', 'X', -8), curl('Left', 9), curl('Right', 9 * (1 - k)))
        r['RightUpperArm'] = [('Y', -17 * (1 - k) + 38 * k), ('X', -18 * k)]
        r['RightLowerArm'] = [('X', -8 * (1 - k)), ('Y', (92 + 16 * w) * k)]
        r['RightHand'] = [('Y', 10 * w)]
        r['Head'] = [('Y', 8 * k), ('X', -2 * k)]
        r['Spine'] = [('Y', -3 * k)]
        r['UpperChest'] = [('Y', 2 * k + .8 * w)]
        r['Hips'] = [('Y', 2 * k)]
        r['LeftUpperLeg'] = r['RightUpperLeg'] = [('Y', -1.2 * k)]
        return r, (0, 0, 0)

    def walk(t):
        r = merge(both('UpperArm', 'Y', 19), curl('Left', 14), curl('Right', 14))
        for side, ph in (('Left', 0), ('Right', math.pi)):
            s = S(t + ph)
            lift = max(0, math.cos(t + ph))
            r[side + 'UpperLeg'] = [('X', -17 * s - 9 * lift)]
            r[side + 'LowerLeg'] = [('X', 5 + 36 * lift ** 1.3)]
            r[side + 'Foot'] = [('X', 11 * s - 8 * lift + 2)]
            r[side + 'Toes'] = [('X', -16 * max(0, -s) ** 2)]
            r[side + 'UpperArm'] = r[side + 'UpperArm'] + [('X', 19 * s)]
            r[side + 'LowerArm'] = [('X', -18 + 10 * s)]
        r['Hips'] = [('Z', -5 * S(t)), ('Y', 1.8 * math.cos(t))]
        r['Spine'] = [('Z', 4 * S(t)), ('X', 2)]
        r['UpperChest'] = [('Z', 6 * S(t)), ('Y', -1.8 * math.cos(t))]
        r['Head'] = [('Z', -5 * S(t))]
        return r, (.008 * math.cos(t), 0, 0)

    def dance(t):
        s = S(t)
        r = merge(curl('Left', 25), curl('Right', 25))
        for side, m in (('Left', 1), ('Right', -1)):
            up = .5 + .5 * m * s
            r[side + 'UpperArm'] = [('Y', m * (10 - 62 * up)), ('X', -22)]
            r[side + 'LowerArm'] = [('Y', -m * (40 + 45 * up)), ('X', -25)]
            bend = 9 + 12 * max(0, m * s)
            r[side + 'UpperLeg'] = [('X', -bend), ('Y', -2.6 * s)]
            r[side + 'LowerLeg'] = [('X', 2 * bend)]
            r[side + 'Foot'] = [('X', -bend)]
        r['Hips'] = [('Y', 5 * s), ('Z', 7 * s)]
        r['Spine'] = [('Y', -7 * s)]
        r['UpperChest'] = [('Y', -5 * s), ('Z', -6 * s)]
        r['Head'] = [('Y', 9 * s)]
        return r, (0, 0, 0)

    action('Idle', 120, idle, 5)
    action('Wave', 90, wave, 3)
    action('Walk', 32, walk, 2)
    action('Dance', 40, dance, 2)
    rig.animation_data.action = bpy.data.actions['Idle']


