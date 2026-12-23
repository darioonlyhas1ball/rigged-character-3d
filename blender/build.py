"""Builds the character, rig, shape keys and animations, then writes .blend and .glb.

    pip install bpy numpy scipy pillow
    python blender/build.py            # add --draft for a quick preview build
"""
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import geo  # noqa: E402
from geo import to_world  # noqa: E402

DRAFT = '--draft' in sys.argv
geo.DRAFT = DRAFT
import character  # noqa: E402
import motion  # noqa: E402
import rig as skel  # noqa: E402

DOCS = os.environ.get('DOCS') or os.path.join(HERE, '..', 'docs')


def polys(F):
    """Faces for Blender. Sheet space is left-handed, so the winding is reversed."""
    return [[c for c in f[::-1] if c >= 0] for f in F.tolist()]


def fuse(meshes, voxel=.8, smooth=5, ratio=.35):
    """Union overlapping solids into one smooth skin with a voxel remesh (sheet units)."""
    m = geo.join(meshes)
    me = bpy.data.meshes.new('tmp')
    me.from_pydata((m.V * [1, 1, -1]).tolist(), [], polys(m.F))
    ob = bpy.data.objects.new('tmp', me)
    bpy.context.collection.objects.link(ob)
    r = ob.modifiers.new('r', 'REMESH')
    r.mode, r.voxel_size = 'VOXEL', voxel
    s = ob.modifiers.new('s', 'SMOOTH')
    s.factor, s.iterations = .5, smooth
    d = ob.modifiers.new('d', 'DECIMATE')
    d.ratio = ratio
    me = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    V = np.array([v.co[:] for v in me.vertices]) * [1, 1, -1]
    F = np.array([(list(p.vertices) + [-1])[:4] for p in me.polygons])
    out = geo.orient(geo.Mesh(V, F))
    bpy.data.objects.remove(ob)
    return out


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
    sk = skel.skeleton()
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
    faces = polys(m.F)
    me.from_pydata(to_world(m.V).tolist(), [], faces)
    keep = (m.F >= 0)[:, ::-1]
    me.uv_layers.new(name='UVMap').data.foreach_set('uv', m.UV[:, ::-1][keep].astype(np.float32).ravel())
    me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
    if m.N is not None:
        # Shading normals differ from the surface here, so keep the real ones for the outline pass
        true = geo.normals(m) * [1, 1, -1]
        me.attributes.new('_OUTLINE', 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', (true[:, [0, 2, 1]] * [1, 1, -1]).astype(np.float32).ravel())
        me.normals_split_custom_set_from_vertices((m.N * [1, 1, -1]).tolist())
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
        idx = np.nonzero(w > 1e-3)[0]
        if len(idx):
            g = ob.vertex_groups.new(name=n)
            q = np.round(w[idx], 3)
            for val in np.unique(q):
                g.add(idx[q == val].tolist(), float(val), 'REPLACE')
    if m.keys:
        ob.shape_key_add(name='Basis')
        for k, kv in m.keys.items():
            ob.shape_key_add(name=k).data.foreach_set('co', to_world(kv).astype(np.float32).ravel())
    ob.parent = rig
    ob.modifiers.new('Armature', 'ARMATURE').object = rig
    return ob


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    parts = character.build(fuse)
    rig = armature()
    tris = 0
    for name, m, tex, col in parts:
        mesh_object(name, m, material(name, tex, col), rig)
        n = len(m.F) + int((m.F[:, 3] >= 0).sum())
        tris += n
        if DRAFT:
            print(f'  {name} {n}')
    if not DRAFT or '--motion' in sys.argv:
        motion.animate(rig)
    os.makedirs(DOCS, exist_ok=True)
    if not DRAFT:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, 'character.blend'), compress=True)
    bpy.ops.export_scene.gltf(filepath=os.path.join(DOCS, 'character.glb'), export_format='GLB', export_attributes=True,
                              export_animation_mode='ACTIONS', export_image_format='WEBP', export_image_quality=92,
                              export_morph_normal=False, export_yup=True, export_optimize_animation_size=True)
    print('bones', len(rig.data.bones), 'triangles', tris, 'parts', len(parts))


main()
