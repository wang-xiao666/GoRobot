"""Standalone AR5 right arm dynamics with a flange-mounted powered spindle."""

import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from .scenes import FPS, direction

MODELS = Path(__file__).resolve().parents[2] / "models"
ARM = "AR5-5_07R-W4C4A2_"
FLIP = np.diag([1.0, -1.0, -1.0])


def station():
    src = ET.parse(MODELS / "mjcf/aviator.xml")
    robot = src.find(f'.//body[@name="{ARM}base"]')
    flange = robot.find(f'.//body[@name="{ARM}flan_link"]')
    flange.remove(flange.find("body"))
    flange.append(
        ET.fromstring("""
        <body name="spindle">
          <joint name="spin" type="hinge" axis="0 0 1"/>
          <inertial pos="0 0 .070" mass=".6" diaginertia=".0013 .0013 .00012"/>
          <geom type="cylinder" pos="0 0 .075" size=".016 .075"/>
          <site name="tip" pos="0 0 .15"/>
        </body>""")
    )
    doc = ET.fromstring("<mujoco><asset/><worldbody/><contact/></mujoco>")
    doc.append(src.find("compiler"))
    doc.find("compiler").set("meshdir", str(MODELS / "meshes"))
    doc.append(src.find("option"))
    doc.append(src.find("default"))
    for element in src.find("asset"):
        if element.get("name", "").startswith(ARM) or element.get("name") in ("white", "grey"):
            doc.find("asset").append(element)
    for pair in src.find("contact"):
        if pair.get("body1", "").startswith(ARM):
            doc.find("contact").append(pair)
    doc.find("worldbody").append(robot)
    model = mj.MjModel.from_xml_string(ET.tostring(doc, encoding="unicode"))
    home = np.fromstring(src.find('.//key[@name="aviator_home"]').get("qpos"), sep=" ")
    index = {j.get("name"): i for i, j in enumerate(src.findall(".//worldbody//joint"))}
    urdf = ET.parse(MODELS / "urdf/aviator.urdf")
    names = [model.joint(i).name for i in range(7)]
    limits = [urdf.find(f'joint[@name="{n}"]/limit') for n in names]
    speed, torque = [[float(limit.get(key)) for limit in limits] for key in ("velocity", "effort")]
    return model, np.r_[[home[index[n]] for n in names], 0.0], np.r_[speed, 40.0], np.r_[torque, 1.0]


class Arm:
    def __init__(self):
        self.m, self.home, self.speed, self.torque = station()
        # Centre the standalone station away from the cockpit base.
        self.home[[1, 3]] = [1.48, 1.95]
        self.d = mj.MjData(self.m)
        self.d.qpos[:] = self.home
        mj.mj_forward(self.m, self.d)
        self.frame = self.d.site_xmat[0].reshape(3, 3) @ FLIP
        self.origin = self.d.site_xpos[0] + self.frame[:, 2] * (-0.021)

    def solve(self, pose):
        m, d = self.m, self.d
        axis = direction(pose[3:5])
        y = np.cross(axis, [1, 0, 0])
        y /= np.linalg.norm(y)
        rot = self.frame @ np.column_stack((np.cross(y, axis), y, axis)) @ FLIP
        pos = self.origin + self.frame @ pose[:3] * 0.001
        j = np.zeros((6, m.nv))
        d.qpos[-1] = 0.0
        for _ in range(40):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            # Use the flange for IK. Spindle rotations are independent of the arm.
            z = d.xmat[-1].reshape(3, 3)
            tip = d.xpos[-1] + 0.15 * z[:, 2]
            err = np.r_[pos - tip, cv2.Rodrigues(rot @ z.T)[0].ravel()]
            if np.linalg.norm(err) < 2.0e-7:
                d.qpos[-1] = pose[5] * 2 * np.pi
                return d.qpos.copy()
            mj.mj_jac(m, d, j[:3], j[3:], tip, m.nbody - 1)
            a = j[:, :7]
            step = a.T @ np.linalg.solve(a @ a.T + np.eye(6) * 1e-6, err)
            d.qpos[:7] = np.clip(d.qpos[:7] + step, *m.jnt_range[:7].T)
        raise ValueError("unreachable")

    def execute(self, start, actions, on_step=None):
        """Only the initial robot state and policy outputs enter the servo loop."""
        m, d = self.m, self.d
        mj.mj_resetData(m, d)
        d.qpos[:] = self.home
        knots = np.stack([self.solve(p) for p in np.vstack([start, start + actions])])
        d.qpos[:] = knots[0]
        dt = m.opt.timestep
        ticks = np.rint(np.arange(len(knots)) / (FPS * dt)).astype(int)
        n = ticks[-1] + 100
        ref = np.stack([np.interp(np.arange(n), ticks, q) for q in knots.T], axis=1)
        velocity = np.gradient(ref, dt, axis=0)
        trace = np.empty((n, 7))
        joints = np.empty((n, m.nq))
        for i in range(n):
            mj.mj_step1(m, d)
            trace[i, :3] = d.site_xpos[0]
            trace[i, 3:6] = -d.site_xmat[0, 2::3]
            trace[i, 6] = d.qpos[-1] / (2 * np.pi)
            joints[i] = d.qpos
            if on_step is not None and (i % 10 == 0 or i == n - 1):
                on_step(i, n, trace[i])
            if d.ncon:
                raise ValueError("self collision")
            if np.any(abs(d.qvel) > self.speed):
                raise ValueError("speed limit")
            accel = 8100 * (ref[i] - d.qpos) + 180 * (velocity[i] - d.qvel)
            mj.mj_mulM(m, d, d.qfrc_applied, accel)
            d.qfrc_applied[:] = np.clip(d.qfrc_applied + d.qfrc_bias, -self.torque, self.torque)
            mj.mj_step2(m, d)
        trace[:, :3] = (trace[:, :3] - self.origin) @ self.frame * 1000
        trace[:, 3:6] = trace[:, 3:6] @ self.frame
        if not np.isfinite(trace).all():
            raise ValueError("unstable")
        return trace, joints, ticks
