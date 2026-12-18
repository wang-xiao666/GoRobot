"""Simulated optics. Only RGB arrays are passed to the controller."""

from itertools import pairwise

import mujoco as mj
import numpy as np

from nodes.bimanual.rig import SIDES

from .optics import (
    BEAD,
    CENTER,
    CLOCK_R,
    CLOCK_SIZE,
    FIELD,
    HEIGHT,
    INDEX,
    POSTS,
    RIGHT,
    UP,
)


def geom(scene, kind, size, pos, color, mat=None):
    g = scene.geoms[scene.ngeom]
    scene.ngeom += 1
    mj.mjv_initGeom(
        g,
        kind,
        np.broadcast_to(size, 3).astype(float),
        np.asarray(pos, dtype=float),
        np.eye(3).ravel() if mat is None else mat.ravel(),
        np.array([*color, 1.0], np.float32),
    )
    g.emission = 1.0
    g.specular = 0.0
    return g


def optics(scene, d):
    # Two reflective spherical collars on each grip shank, plus a rotary
    # index on the output, physically identical for smooth and threaded rods.
    for i, side in enumerate(SIDES):
        b = d.body(side + "_tool")
        direction = b.xmat.reshape(3, 3)[:, 1] * (1 if i else -1)
        for t in POSTS:
            geom(
                scene,
                mj.mjtGeom.mjGEOM_SPHERE,
                BEAD * 0.001,
                b.xpos + direction * t * 0.001,
                (1, 0, 1),
            )
    p = d.geom("peg")
    b = d.body("right_tool")
    a = p.xmat.reshape(3, 3)
    # Output angle is encoded spatially by four paint dots, not numeric data.
    center = b.xpos + a[:, 2] * INDEX * 0.001
    for i, rgb in enumerate([(1, 1, 0), (0, 1, 0), (0, 1, 1), (1, 0, 0)]):
        u = [a[:, 0], -a[:, 1], -a[:, 0], a[:, 1]][i]
        geom(
            scene,
            mj.mjtGeom.mjGEOM_SPHERE,
            CLOCK_SIZE * 0.001,
            center + u * CLOCK_R * 0.001,
            rgb,
        )


def helix(scene, model, d, case, reuse=False):
    p = d.geom("peg")
    if case.task != "thread":
        return
    for g in scene.geoms[: scene.ngeom]:
        if g.objid == p.id and g.objtype == mj.mjtObj.mjOBJ_GEOM:
            g.size[0] -= 0.00042
    z = np.linspace(-23.5, 23.5, round(47 / case.pitch * 20))
    theta = z * 2 * np.pi / case.pitch
    r = case.diameter * 0.5 - 0.24
    pts = (
        np.stack((r * np.cos(theta), r * np.sin(theta), z), axis=1)
        @ p.xmat.reshape(3, 3).T
        * 0.001
        + p.xpos
    )
    for a, b in pairwise(pts):
        if reuse:
            g = scene.geoms[scene.ngeom]
            scene.ngeom += 1
        else:
            g = geom(scene, mj.mjtGeom.mjGEOM_CAPSULE, 0.0, a, (0.13, 0.15, 0.16))
            g.emission = 0.0
        mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, 0.00039, a, b)


class Cameras:
    def __init__(self, robot, scale=4):
        self.previous = None
        self.scale = scale
        m = robot.m
        m.vis.global_.offwidth = FIELD * scale
        m.vis.global_.offheight = HEIGHT * scale
        m.vis.quality.numslices = 48
        m.vis.quality.numstacks = 24
        m.vis.quality.offsamples = 4
        self.r = mj.Renderer(m, HEIGHT * scale, FIELD * scale, max_geom=1600)
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3] = 0
        self.opt.sitegroup[:] = 0
        self.robot = robot

    def capture(self, case, detail=True):
        m, d = self.robot.m, self.robot.d
        r = self.r
        r.update_scene(d, scene_option=self.opt)
        sc = r.scene
        sc.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        sc.flags[mj.mjtRndFlag.mjRND_FOG] = 0
        for light in sc.lights[: sc.nlight]:
            light.ambient[:] = 0.86
            light.diffuse[:] = 0.10
            light.specular[:] = 0
        if detail:
            key = (case.task, case.pitch, sc.ngeom)
            helix(sc, m, d, case, key == self.previous)
            self.previous = key
        else:
            self.previous = None
        optics(sc, d)
        pair = []
        for up in UP:
            for cam in sc.camera:
                cam.orthographic = 1
                cam.pos[:] = CENTER * 0.001 + np.cross(RIGHT, up) * 0.8
                cam.forward[:] = -np.cross(RIGHT, up)
                cam.up[:] = up
                cam.frustum_center = 0
                cam.frustum_top = HEIGHT * 0.0005
                cam.frustum_bottom = -HEIGHT * 0.0005
                cam.frustum_near = 0.05
                cam.frustum_far = 2.0
            pair.append(r.render())
        return pair

    def close(self):
        self.r.close()
