"""MuJoCo convex distances for the AVIATOR retarget command space."""
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import mujoco as mj


class LinkDistances:
    def __init__(self, path, sides):
        # Compile a query-only model so MuJoCo builds convex support graphs
        # for the visual-only hands. Do not change contacts in the simulator.
        root = ET.parse(path).getroot()
        root.find("default/default[@class='visual']/geom").set("contype", "8")
        compiler = root.find("compiler")
        compiler.set("meshdir", str((Path(path).parent/compiler.get("meshdir")).resolve()))
        for node in root.iter("texture"):
            if node.get("file"):
                node.set("file", str((Path(path).parent/node.get("file")).resolve()))
        self.model = m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_CONTACT)
        m.opt.ccd_iterations = 100
        m.opt.ccd_tolerance = 1e-7
        self.data = mj.MjData(m)
        mj.mj_resetDataKeyframe(m, self.data, mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, "aviator_home"))
        self.names, rows, offsets = [], [], []
        self.joints = []
        roots = []
        for side in sides:
            for drive in (side.arm, side.hand):
                first = len(self.names)
                self.names.extend(side.prefix+n for n in drive.names)
                for name, (i, gain, bias) in drive.relations.items():
                    j = m.joint(side.prefix+name).id
                    if m.jnt_type[j] != mj.mjtJoint.mjJNT_HINGE:
                        raise ValueError("Expected AVIATOR rotary joints")
                    self.joints.append(j)
                    rows.append((first+i, gain))
                    offsets.append(bias)
            root = m.jnt_bodyid[m.joint(side.prefix+side.arm.names[0]).id]
            roots.append(m.body_parentid[root])
        self.address = m.jnt_qposadr[self.joints]
        self.offset = np.array(offsets)
        self.project = np.zeros((m.nv, len(self.names)))
        for j, (index, gain) in zip(self.joints, rows):
            self.project[m.jnt_dofadr[j], index] = gain
        self.expand = self.project[m.jnt_dofadr[self.joints]]
        owner = np.full(m.nbody, -1)
        for b in range(1, m.nbody):
            owner[b] = roots.index(b) if b in roots else owner[m.body_parentid[b]]
        # Include the visual hulls of fingers, sensors and flanges. The stock
        # MJCF does not enable physics contacts on all of these geometries.
        ids = np.flatnonzero((owner[m.geom_bodyid] >= 0) & (m.geom_group == 2))
        if len(set(roots)) != 2 or not set(m.jnt_bodyid[self.joints]) <= set(m.geom_bodyid[ids]):
            raise ValueError("Missing robot collision meshes")
        i, j = np.triu_indices(len(ids), 1)
        a, b = m.geom_bodyid[ids[i]], m.geom_bodyid[ids[j]]
        same = owner[a] == owner[b]
        wa, wb = m.body_weldid[a], m.body_weldid[b]
        adjacent = (wa == wb) | (m.body_weldid[m.body_parentid[wa]] == wb) | (m.body_weldid[m.body_parentid[wb]] == wa)
        # These four nested assemblies overlap in the factory home pose.
        # Keep all their other pairs, including opposite-arm counterparts.
        nested = set()
        for tag, side in (("L", "left"), ("R", "right")):
            prefix = "AR5-5_07"+tag+"-W4C4A2_link"
            nested.add((m.body(prefix+"5").id, m.body(prefix+"7").id))
            nested.add((m.body(tag.lower()+"_base_link").id, m.body(side+"_thumb_2").id))
        keep = ~(same & adjacent) & np.array([(l, r) not in nested for l, r in zip(a, b)])
        self.a, self.b = ids[i[keep]], ids[j[keep]]
        self.same = same[keep]
        static = (wa[keep] == 0) & (wb[keep] == 0)
        self.margin = np.where(self.same, .0012, np.where(static, .012, .035))
        # The opposed thumb and flexion drives have different settling times.
        # Keep additional clearance against the four other fingers.
        thumb = np.array(["_thumb_" in m.body(i).name for i in range(m.nbody)])
        finger = np.array([any(f"_{f}_" in m.body(i).name for f in ("index", "middle", "ring", "little"))
                           for i in range(m.nbody)])
        self.pinch = self.same & ((thumb[a] & finger[b]) | (finger[a] & thumb[b]))[keep]
        self.margin[self.pinch] = .004
        # The palm/fingers sweep a large arc as the wrist rotates, especially
        # if arm and hand tracking resume at different times.
        distal = np.array([not m.body(i).name.startswith("AR5-5_07") for i in range(m.nbody)])
        self.margin[~self.same & (distal[a] | distal[b])[keep]] = .050
        self.ids = ids
        self.jac = np.zeros((2, 3, m.nv))
        self.line = np.zeros(6)
        self.aabb = m.geom_aabb
        self.threshold = np.where(self.same, self.margin+.003, self.margin+.035)

    def near(self, q, gradients=False):
        m, d = self.model, self.data
        d.qpos[self.address] = self.expand @ q + self.offset
        mj.mj_fwdPosition(m, d)
        rot = d.geom_xmat.reshape(-1, 3, 3)
        center = d.geom_xpos + np.einsum("ijk,ik->ij", rot, self.aabb[:, :3])
        radius = np.einsum("ijk,ik->ij", abs(rot), self.aabb[:, 3:])
        limit = self.threshold if gradients else self.margin
        ids = np.arange(len(self.a))
        for axis in (2, 1, 0):
            i, j = self.a[ids], self.b[ids]
            ids = ids[abs(center[i, axis]-center[j, axis]) <= radius[i, axis]+radius[j, axis]+limit[ids]]
        result = {}
        for k in ids:
            i, j = self.a[k], self.b[k]
            # Use the same narrow phase for both gradient and feasibility
            # checks. A zero from native GJK can also mean non-convergence.
            distance = mj.mj_geomDistance(m, d, i, j, self.threshold[k], self.line)
            if abs(distance) < 1e-9:
                flags = m.opt.disableflags
                try:
                    m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_NATIVECCD)
                    distance = mj.mj_geomDistance(m, d, i, j, self.threshold[k], self.line)
                finally:
                    m.opt.disableflags = flags
            if distance >= limit[k]:
                continue
            gap = distance-self.margin[k]
            if not gradients:
                result[k] = gap
                continue
            normal = self.line[3:]-self.line[:3]
            if abs(distance) < 1e-9:
                continue
            normal /= distance
            mj.mj_jac(m, d, self.jac[0], None, self.line[:3], m.geom_bodyid[i])
            mj.mj_jac(m, d, self.jac[1], None, self.line[3:], m.geom_bodyid[j])
            result[k] = gap, normal @ (self.jac[1]-self.jac[0]) @ self.project
        return result
