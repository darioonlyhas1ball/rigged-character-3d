"""Collects every part of the character: (name, mesh, texture, plain colour)."""
import numpy as np

import body
import hair
import head
import outfit
import rig
from geo import *


def build(fuse):
    P = []
    add = lambda n, m, tex=None, col=None: P.append((n, m, tex, col))
    G = head.head_grid(96, 144)
    only = rig.only('Head')
    add('Face', orient(grid(G, True, True, True), (0, 760, 90)).weight(rig.torso), bake(G, head.face_paint, 2048, 1536, True))
    eye, lash, low, E = head.eye_parts()
    tex = bake(E, head.eye_paint, 512, 512, False)
    add('Eyes', both(eye.weight(only)), tex)
    add('Lashes', both(lash.weight(only)), None, hexc('3a2836'))
    add('LowerLashes', both(low.weight(only)), None, hexc('a37f88'))
    add('Brows', both(head.brow().weight(only)), None, hexc('8a7078'))
    m, M = head.mouth()
    add('Mouth', m.weight(only), bake(M, head.mouth_paint, 64, 64, False))
    e, EG = head.ear()
    add('Ears', both(e.weight(only)), bake(EG, head.ear_paint, 512, 256, True))
    n, NG = head.neck()
    add('Neck', n.weight(rig.torso), bake(NG, head.neck_paint, 512, 256, True))
    strap, ring = head.choker()
    add('Choker', strap.weight(rig.only('Neck')), None, hexc('b9a6d8'))
    add('Metal', ring.weight(rig.only('Neck')), None, hexc('c3b8c8'))
    for name, m, tex in hair.build():
        add(name, m, tex, hexc('ddd1ec'))
    # Clothes
    m, G = outfit.shirt()
    add('Shirt', m, bake(G, outfit.shirt_paint, 1536, 1024, True))
    m, G = outfit.jacket()
    add('Jacket', m, bake(G, outfit.jacket_paint, 4096, 2048, False))
    m, G = outfit.sleeve()
    add('Sleeves', both(m), bake(G, outfit.sleeve_paint, 1536, 2048, True))
    m, G = outfit.ruffle()
    add('Ruffles', both(m), bake(G, outfit.ruffle_paint, 64, 256, False))
    m, G, lapel = outfit.collar()
    add('Collar', m, bake(G, outfit.collar_paint, 512, 2048, False))
    tape, G, pull = outfit.zipper(lapel)
    add('Zipper', tape, bake(G, outfit.zipper_paint, 128, 4096, True))
    P[[p[0] for p in P].index('Metal')] = ('Metal', join([ring.weight(rig.only('Neck')), pull]), None, hexc('c3b8c8'))
    m, G = outfit.shorts()
    add('Shorts', both(m), bake(G, outfit.shorts_paint, 1536, 768, True))
    # Legs and hands
    m, G = body.legs()
    add('Legs', both(m), bake(G, body.leg_paint, 1024, 1024, True))
    m, G = body.warmer()
    add('LegWarmers', both(m), bake(G, body.warmer_paint, 1536, 1024, True))
    m, G = body.shoe_sole()
    add('Soles', both(m), bake(G, body.sole_paint, 2048, 256, True))
    m, G = body.shoe_upper()
    add('Shoes', both(m), bake(G, body.shoe_paint, 1536, 1024, True))
    add('Laces', both(body.laces()), None, hexc('f7f3f9'))
    add('Hands', both(body.hand(fuse)), None, hexc('fceae6'))
    return P
