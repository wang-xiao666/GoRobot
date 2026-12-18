"""AR5 pair and RH56E2 hands. Coordinates in metres and radians."""

import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

BASE = Path(__file__).resolve().parents[2] / "models"
SIDES = ("left", "right")
HANDLE = np.array([0.032, 0.0, 0.108])
ROT = np.array(
    [[[0, 0, 1], [-1, 0, 0], [0, -1, 0]], [[0, 0, 1], [1, 0, 0], [0, 1, 0]]], float
)
FINGERS = ("index", "middle", "ring", "little")


def vector(v):
    return " ".join(map(str, v))


def matrix(axis):
    # Working X across the bench, Y points from the right hand to the left.
    z = np.cross([1.0, 0.0, 0.0], axis)
    z /= np.linalg.norm(z)
    return np.column_stack([np.cross(axis, z), axis, z])


def base_xml():
    src = ET.parse(BASE / "mjcf/aviator.xml")
    root = ET.fromstring("<mujoco><asset/><worldbody/><contact/></mujoco>")
    for tag in ("compiler", "option", "default"):
        root.append(src.find(tag))
    root.find("compiler").set("meshdir", str(BASE / "meshes"))
    root.find("option").attrib.update(
        timestep="0.002", impratio="10", iterations="30", tolerance="1e-9"
    )
    names = set()
    joints = []
    for side in SIDES:
        prefix = "AR5-5_07" + side[0].upper() + "-W4C4A2_"
        base = src.find(f'.//body[@name="{prefix}base"]')
        root.find("worldbody").append(base)
        for g in base.iter("geom"):
            names.add(g.get("mesh"))
        for j in base.iter("joint"):
            joints.append(j.get("name"))
            # High reflected inertia approximates stiff prescribed joints during contact.
            j.set("armature", "500")
        for pair in src.find("contact"):
            if pair.get("body1", "").startswith(prefix):
                root.find("contact").append(pair)
    for a in src.find("asset"):
        if a.get("name") in names | {"white", "grey"}:
            root.find("asset").append(a)
    home = np.fromstring(src.find('.//key[@name="aviator_home"]').get("qpos"), sep=" ")
    mapping = {
        j.get("name"): q for j, q in zip(src.findall(".//worldbody//joint"), home)
    }
    return root, np.array([mapping[n] for n in joints])


def station(optical=False):
    root, home = base_xml()
    hardware(root, optical)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode")), home


class Robot:
    def __init__(self, optical=False):
        self.m, self.home = station(optical)
        self.shoulder_limit = 1.84 if optical else None
        self.m.opt.disableflags |= mj.mjtDisableBit.mjDSBL_MIDPHASE
        self.home[[1, 20]] = 1.08
        self.d = mj.MjData(self.m)
        self.palms = [self.m.body(s + "_base_link").id for s in "lr"]
        self.arm = np.array([np.arange(i * 19, i * 19 + 7) for i in range(2)])
        self.reset()

    def reset(self):
        mj.mj_resetData(self.m, self.d)
        self.d.qpos[:38] = self.home
        mj.mj_forward(self.m, self.d)

    def solve(self, targets, d, loops=40):
        m = self.m
        J = np.empty((6, m.nv))
        for k in range(loops):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            errmax = 0
            for i, (point, rot) in enumerate(targets):
                b = self.palms[i]
                r = d.xmat[b].reshape(3, 3)
                p = d.xpos[b] + r @ HANDLE
                err = np.concatenate([point - p, cv2.Rodrigues(rot @ r.T)[0].ravel()])
                errmax = max(errmax, np.linalg.norm(err))
                if np.linalg.norm(err) < 1e-6:
                    continue
                mj.mj_jac(m, d, J[:3], J[3:], p, b)
                idx = self.arm[i]
                jac = J[:, idx]
                step = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(6) * 1e-6, err)
                if (
                    self.shoulder_limit is not None
                    and d.qpos[idx[1]] + step[1] > self.shoulder_limit
                ):
                    # Link 2 can hit the base before its nominal joint limit.
                    # Constrain that joint and solve the residual with the other six.
                    step[1] = self.shoulder_limit - d.qpos[idx[1]]
                    free = [0, 2, 3, 4, 5, 6]
                    reduced = jac[:, free]
                    step[free] = reduced.T @ np.linalg.solve(
                        reduced @ reduced.T + np.eye(6) * 1e-6,
                        err - jac[:, 1] * step[1],
                    )
                d.qpos[idx] = np.clip(
                    d.qpos[idx] + np.clip(step, -0.16, 0.16), *m.jnt_range[idx].T
                )
            if errmax < 1e-6:
                return d.qpos[:38].copy()
        raise ValueError("ik")


CLOSE = np.r_[
    1.54, 0.53, 0.53 * 0.8392, 0.53 * 0.8392 * 0.891, np.tile([1.07, 1.07 * 1.0843], 4)
]
SPAN = 0.176
PAD = 0.008
RADIUS = 0.0175
PUSH = 0.00018


def hardware(root, optical=False):
    # Spherical tactile proxies fixed in link coordinates. Calibrate at
    # nominal closure against a 35 mm cylindrical T grip.
    sample = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mj.MjData(sample)
    for i in (0, 1):
        d.qpos[19 * i + 7 : 19 * i + 19] = CLOSE
    mj.mj_forward(sample, d)
    for i, side in enumerate(SIDES):
        base = side[0] + "_base_link"
        b = d.body(base)
        normal = 1 if i == 0 else -1

        def pad(name, theta, y, push=PUSH, b=b, base=base, i=i):
            link = d.body(name)
            off = HANDLE + np.array(
                [
                    (RADIUS + PAD - push) * np.cos(theta),
                    y,
                    (RADIUS + PAD - push) * np.sin(theta),
                ]
            )
            local = (
                b.xpos + b.xmat.reshape(3, 3) @ off - link.xpos
            ) @ link.xmat.reshape(3, 3)
            body = root.find(f'.//body[@name="{name}"]')
            ET.SubElement(
                body,
                "geom",
                name=name + "_pad" + str(y),
                type="sphere",
                size=str(PAD),
                pos=vector(local),
                group="3",
                contype=str((72 if name == base else 8) << i),
                conaffinity="0",
                friction="1.6 .003 .001",
                solref=".006 1",
                solimp=".94 .99 .002",
                rgba="0 0 0 0",
            )

        for j in range(4):
            pad(base, np.pi, normal * (-0.033 + 0.021 * j))
        for f, y in zip(FINGERS, [-0.038, -0.016, 0.005, 0.026]):
            pad(side + "_" + f + "_1", 1.13, y * normal, -0.00018)
            pad(side + "_" + f + "_2", 0.25065566, y * normal)
        pad(side + "_thumb_2", -1.4454685, -0.012 * normal)
        part = ET.SubElement(
            root.find("worldbody"), "body", name=side + "_tool", gravcomp="1"
        )
        for j in range(3):
            ET.SubElement(
                part, "joint", type="slide", axis=vector(np.eye(3)[j]), damping="1.6"
            )
        if i:
            ET.SubElement(part, "joint", type="hinge", axis="0 1 0", damping=".0015")
        ET.SubElement(
            part, "inertial", mass=".125", pos="0 0 0", diaginertia=".0007 .00024 .0007"
        )
        ET.SubElement(
            part,
            "geom",
            name=side + "_grip",
            type="cylinder",
            size=f"{RADIUS} .063",
            contype="0",
            conaffinity=str(8 << i),
            friction="1.6 .003 .001",
            solref=".006 1",
            solimp=".94 .99 .002",
            rgba=".13 .2 .27 1",
        )

        def visual(kind, pos, size, color, part=part):
            ET.SubElement(
                part,
                "geom",
                type=kind,
                pos=vector(pos),
                size=vector(size),
                contype="0",
                conaffinity="0",
                rgba=color,
            )

        color = ".07 .67 .86 1" if i else ".94 .45 .04 1"
        # Stop rings at the ends of the rubber grip retain the fingers.
        for stop in [0.0435, -0.0405]:
            ET.SubElement(
                part,
                "geom",
                type="cylinder",
                size=".028 .002",
                pos=vector([0, 0, stop]),
                contype="0",
                conaffinity=str(64 << i),
                solref=".006 1",
                solimp=".94 .99 .002",
                rgba=color,
            )
        # Bring the crossbar closer to the grip so both optical collars
        # remain visible from the two fixed camera directions.
        beam = 0.052 if optical else 0.07
        for sign in [-1, 1]:
            visual("cylinder", [0, 0, sign * 0.058], [0.018, 0.004], color)
            visual(
                "box",
                [0, -normal * (beam / 2 - 0.003), sign * 0.068],
                [0.011, beam / 2 + 0.007, 0.007],
                color,
            )
        visual("box", [0, -normal * beam, 0], [0.011, 0.008, 0.069], color)
        ET.SubElement(
            part,
            "geom",
            type="cylinder",
            pos=vector([0, -normal * (0.09 if optical else 0.102), 0]),
            size=".003 .038" if optical else ".010 .026",
            zaxis="0 1 0",
            contype="0",
            conaffinity="0",
            rgba=".49 .56 .64 1",
        )
        if i:
            rotor = ET.SubElement(part, "body", name="fastener", gravcomp="1")
            ET.SubElement(rotor, "joint", name="clutch", type="hinge", axis="0 1 0")
            ET.SubElement(
                rotor,
                "inertial",
                mass=".02",
                pos="0 .15 0",
                diaginertia=".00001 .00001 .00001",
            )
            ET.SubElement(
                rotor,
                "geom",
                type="cylinder",
                name="peg",
                zaxis="0 1 0",
                size=".009 .024",
                pos=vector([0, SPAN - 0.024, 0]),
                contype="32",
                conaffinity="0",
                rgba=".83 .86 .91 1",
            )
        else:
            for j in range(24):
                ET.SubElement(
                    part,
                    "geom",
                    type="box",
                    name=f"wall{j}",
                    euler=f"0 {2 * np.pi * j / 24} 0",
                    size=".005 .024 .002",
                    pos=vector([0.013, 0.024 - SPAN, 0]),
                    contype="0",
                    conaffinity="32",
                    rgba=".58 .64 .72 1",
                )
    ET.SubElement(
        root.find("worldbody"),
        "geom",
        type="box",
        pos="-.64 0 -.4",
        size=".68 .66 .02",
        contype="0",
        conaffinity="0",
        rgba=".14 .2 .25 1",
    )
