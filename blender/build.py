"""Builds the character, rig, shape keys and animations, then writes .blend and .glb.

    pip install bpy numpy scipy
    python blender/build.py
"""
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import character as ch  # noqa: E402
from geo import to_world  # noqa: E402

DOCS = os.path.join(HERE, '..', 'docs')
FPS = 30


def fuse(meshes):
    """Union overlapping solids into one smooth skin with a voxel remesh."""
    obs = []
    for m in meshes:
        me = bpy.data.meshes.new('tmp')
        me.from_pydata([tuple(v) for v in m.V], [], [f[::-1] for f in m.F])
        ob = bpy.data.objects.new('tmp', me)
        bpy.context.collection.objects.link(ob)
        obs.append(ob)
    bpy.ops.object.select_all(action='DESELECT')
    for o in obs:
        o.select_set(True)
    ob = obs[0]
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.join()
    r = ob.modifiers.new('r', 'REMESH')
    r.mode, r.voxel_size = 'VOXEL', 0.75
    s = ob.modifiers.new('s', 'SMOOTH')
    s.factor, s.iterations = .5, 5
    d = ob.modifiers.new('d', 'DECIMATE')
    d.ratio = .3
    me = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    V = np.array([v.co[:] for v in me.vertices])
    F = [tuple(p.vertices) for p in me.polygons]
    from geo import normals
    if ((V - V.mean(0)) * normals(V, F)).sum() < 0:
        F = [f[::-1] for f in F]
    bpy.data.objects.remove(ob)
    return V, F


def material(name, tex, col):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    bsdf.inputs['Roughness'].default_value = .85 if name != 'Metal' else .35
    bsdf.inputs['Specular IOR Level'].default_value = .2
    if tex is not None:
        h, w = tex.shape[:2]
        img = bpy.data.images.new(name, w, h)
        px = np.ones((h, w, 4), np.float32)
        px[..., :3] = tex[::-1]
        img.pixels.foreach_set(px.ravel())
        img.pack()
        node = mat.node_tree.nodes.new('ShaderNodeTexImage')
        node.image = img
        mat.node_tree.links.new(node.outputs['Color'], bsdf.inputs['Base Color'])
    else:
        c = np.where(col <= .04045, col / 12.92, ((col + .055) / 1.055) ** 2.4)
        bsdf.inputs['Base Color'].default_value = (*c, 1)
    return mat


def armature():
    arm = bpy.data.armatures.new('Rig')
    ob = bpy.data.objects.new('Rig', arm)
    bpy.context.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode='EDIT')
    sk = ch.skeleton()
    for n, (a, b, _) in sk.items():
        e = arm.edit_bones.new(n)
        e.head, e.tail = Vector(to_world(a)), Vector(to_world(b))
    for n, (a, b, p) in sk.items():
        if p:
            e = arm.edit_bones[n]
            e.parent = arm.edit_bones[p]
            e.use_connect = (e.head - e.parent.tail).length < 1e-5
    bpy.ops.object.mode_set(mode='OBJECT')
    ob.show_in_front = True
    return ob


def mesh_object(name, m, mat, rig):
    me = bpy.data.meshes.new(name)
    V = to_world(m.V)
    me.from_pydata(V.tolist(), [], [f[::-1] for f in m.F])      # sheet space is left-handed
    uv = me.uv_layers.new(name='UVMap')
    uv.data.foreach_set('uv', np.array([c for u in m.UV for c in u[::-1]], np.float32).ravel())
    me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    # At most four influences per vertex, normalised
    names = list(m.W)
    W = np.array([m.W[n] for n in names])
    if len(names) > 4:
        W[W < np.sort(W, 0)[-4]] = 0
    assert (W.sum(0) > .5).all(), name
    W /= W.sum(0)
    for n, w in zip(names, W):
        if w.max() < 1e-4:
            continue
        g = ob.vertex_groups.new(name=n)
        for i in np.nonzero(w > 1e-4)[0]:
            g.add([int(i)], float(w[i]), 'REPLACE')
    if m.keys:
        ob.shape_key_add(name='Basis')
        for k, kv in m.keys.items():
            sk = ob.shape_key_add(name=k)
            sk.data.foreach_set('co', to_world(kv).astype(np.float32).ravel())
    ob.parent = rig
    ob.modifiers.new('Armature', 'ARMATURE').object = rig
    return ob


# ------------------------------------------------------------------ animation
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
            for bone, pts in (('Foot', ((806, 1003), (720, 1003))), ('Toes', ((662, 998), (690, 1003)))):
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
            r[side + 'UpperLeg'] = [('X', -24 * s - 9 * lift)]
            r[side + 'LowerLeg'] = [('X', 6 + 46 * lift ** 1.3)]
            r[side + 'Foot'] = [('X', 14 * s - 8 * lift + 2)]
            r[side + 'Toes'] = [('X', -16 * max(0, -s) ** 2)]
            r[side + 'UpperArm'] = r[side + 'UpperArm'] + [('X', 24 * s)]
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


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = FPS
    parts = ch.build_parts(fuse)
    rig = armature()
    tris = 0
    for name, m, tex, col in parts:
        ob = mesh_object(name, m, material(name, tex, col), rig)
        tris += sum(len(f) - 2 for f in m.F)
    animate(rig)
    bpy.context.scene.frame_end = 120
    os.makedirs(DOCS, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, 'character.blend'), compress=True)
    bpy.ops.export_scene.gltf(filepath=os.path.join(DOCS, 'character.glb'), export_format='GLB',
                              export_animation_mode='ACTIONS', export_image_format='WEBP', export_image_quality=92,
                              export_morph_normal=False, export_yup=True, export_optimize_animation_size=True)
    print('bones', len(rig.data.bones), 'triangles', tris, 'parts', len(parts))


main()
