"""Receding-horizon joint reference control for the local AVIATOR simulation."""
from pathlib import Path

import numpy as np

from .collision import LinkDistances


class JointMPC:
    """Predict servo response to increments of the limited position command."""
    def __init__(self, mapper, model):
        self.robot = LinkDistances(Path(model), mapper.sides.values())
        self.sides = mapper.sides
        self.lateral = mapper.pair.crossing.lateral
        self.groups = [(k, group, d) for k, side in mapper.sides.items()
                       for group, d in (("arm", side.arm), ("hand", side.hand))]
        # Simulation wire order differs from the URDF traversal order.
        channels = ("opposition", "thumb", "index", "middle", "ring", "little")
        self.hand_order = {k: [channels.index(f) for f in d.features]
                           for k, g, d in self.groups if g == "hand"}
        self.motion_since = {}
        self.q = np.concatenate([d.q for _, _, d in self.groups])
        self.low = np.concatenate([d.low for _, _, d in self.groups])
        self.high = np.concatenate([d.high for _, _, d in self.groups])
        self.speed = np.concatenate([d.speed for _, _, d in self.groups])
        self.rest = self.q.copy()
        self.n = 12
        self.u = np.zeros((self.n, len(self.q)))
        self.prev = np.zeros_like(self.q)
        self.t = np.tril(np.ones((self.n, self.n)))
        self.diff = np.eye(self.n)-np.eye(self.n, k=-1)
        self.cache_dt = None
        self.feedback = {}
        self.last = 0
        self.feedback_used = False

    def matrices(self, dt):
        # x(k+1) = a*x(k)+(1-a)*q(k+1), q(k+1) = q(k)+u(k).
        # Condense the horizon into a strictly convex quadratic in u.
        if self.cache_dt == dt:
            return
        self.cache_dt = dt
        a = np.exp(-dt/.085)
        self.decay = a**np.arange(1, self.n+1)[:, None]
        idx = np.arange(self.n)
        self.response = 1-a**np.maximum(idx[:, None]-idx[None, :]+1, 0)
        self.h = (self.response.T @ self.response + .32*self.t.T @ self.t +
                  .12*np.eye(self.n)+.75*self.diff.T @ self.diff)
        self.rate = 1/np.max(abs(self.h).sum(axis=1))

    def measure(self, now):
        actual = self.q.copy()
        i = 0
        self.feedback_used = False
        for name, group, drive in self.groups:
            span = slice(i, i+len(drive.q))
            i = span.stop
            data = self.feedback.get(group, {})
            section = data.get(group+"s")
            if not isinstance(section, dict) or not isinstance(data.get("sample_mono_us"), int):
                continue
            msg = section.get(name)
            if not isinstance(msg, dict) or not msg.get("valid"):
                continue
            if not 0 <= now-data.get("sample_mono_us", 0) <= 45000:
                continue
            key = "joint_position" if group == "arm" else "drive_position_normalized"
            try:
                value = np.asarray(msg.get(key), dtype=float)
            except (ValueError, TypeError, OverflowError):
                continue
            if value.shape != drive.q.shape or not np.isfinite(value).all():
                continue
            if group == "hand":
                value = drive.high-(drive.high-drive.low)*value[self.hand_order[name]]
            actual[span] = np.clip(value, drive.low, drive.high)
            self.feedback_used = True
        return actual

    def wrist_order(self, tracking):
        # First-order signed wrist separation, expressed in drive coordinates.
        # Prevent avoidance from giving up a confirmed crossing unnecessarily.
        if not all(s.get("crossing") and s["arm"] for s in tracking.values()):
            return None
        row, distance, start = np.zeros_like(self.q), 0., 0
        for key, group, drive in self.groups:
            span = slice(start, start+len(drive.q))
            start = span.stop
            if group == "arm":
                axis = self.lateral if key == "left" else -self.lateral
                point = self.sides[key].anatomy.wrist
                wrist, _, _, jac = drive.forward(self.q[span], point)
                distance += axis @ wrist
                row[span] = axis @ jac[:3]
        return distance, row

    def plan(self, goal, actual, active, dt, order=None):
        self.matrices(dt)
        bound = self.speed*dt*active
        drift = self.decay*(actual-self.q)
        rhs = self.response.T @ (goal-self.q-drift) + .32*self.t.T @ np.broadcast_to(goal-self.q, self.u.shape)
        rhs[0] += .75*self.prev
        u = np.vstack((self.u[1:], self.u[-1:]))
        # Project each horizon interval onto the joint speed/position box.
        for _ in range(9):
            u = np.clip(u+self.rate*(rhs-self.h @ u), -bound, bound)
            path = np.clip(self.q+self.t @ u, self.low, self.high)
            u[1:] = path[1:]-path[:-1]
            u[0] = path[0]-self.q
        # Soft one-sided task. Correct lost lateral separation gradually,
        # before projecting the higher-priority collision planes.
        if order is not None:
            distance, row = order
            path = self.t @ u
            deficit = np.clip(distance+.065+path @ row, 0., .30*dt*np.arange(1, self.n+1))
            path -= np.outer(deficit, row)/(.01+row @ row)
            path = np.clip(path, self.low-self.q, self.high-self.q)
            u = np.clip(np.diff(path, axis=0, prepend=np.zeros_like(path[:1])), -bound, bound)
        contacts = self.robot.near(self.q, True)
        self.contacts = contacts
        if contacts:
            keys = list(contacts)
            gaps = np.array([contacts[k][0] for k in keys])
            jac = np.stack([contacts[k][1] for k in keys])
            normals = jac*active
            reserve = np.where(self.robot.same[keys], .0003, .005)
            limit = np.minimum(0., np.minimum(reserve, .7*gaps)-gaps)
            # The predicted servo position is a convex combination of the
            # feedback and the knot commands. When feedback lags inside a
            # margin, also ask for separation in the direction of its deficit.
            lag = np.maximum(0., -gaps-jac @ (actual-self.q))
            limit += np.minimum(reserve, .35*lag)
            # Alternating half-space projections at each knot. Reapply the
            # drive limits after contact corrections, including for idle digits.
            for _ in range(4):
                path = self.t @ u
                deficit = limit-path @ normals.T
                violated = np.flatnonzero(np.max(deficit, axis=0) > 1e-8)
                if not len(violated):
                    break
                for k in violated:
                    normal = normals[k]
                    norm2 = normal @ normal
                    if norm2 > 1e-12:
                        path += np.outer(np.maximum(0., limit[k]-path @ normal), normal/norm2)
                path = np.clip(path, self.low-self.q, self.high-self.q)
                u = np.clip(np.diff(path, axis=0, prepend=np.zeros_like(path[:1])), -bound, bound)
        self.u = u
        return np.clip(self.q+u[0], self.low, self.high)

    def control(self, tracking, now, restart):
        dt = .010 if not self.last else np.clip(round((now-self.last)*1e-3), 1., 15.)*.001
        self.last = now
        actual = self.measure(now)
        if restart:
            self.motion_since.clear()
            self.u.fill(0.)
            self.prev.fill(0.)
            self.rest = self.q.copy()
        target = np.concatenate([d.q for _, _, d in self.groups])
        active = np.concatenate([np.full(len(d.q), tracking[k][g]) for k, g, d in self.groups])
        # A bounded play operator suppresses small direction reversals without
        # accumulating an unlimited offset during slow intentional motion.
        err = target-self.rest
        quiet = {}
        for k, state in tracking.items():
            stamp = state["arm_sample_us"]
            if not state.get("directed_motion") or not state["arm"]:
                self.motion_since.pop(k, None)
            else:
                self.motion_since.setdefault(k, stamp)
            moving = stamp-self.motion_since.get(k, stamp) >= 65000
            quiet[k] = state["source"] == "MODEL" and not moving and not state.get("crossing")
        band = np.concatenate([np.full(len(d.q), .012 if g == "hand" else
                                       np.radians(3.8 if quiet[k] else .32))
                               for k, g, d in self.groups])
        scale = np.clip((np.abs(err)-band)/(2*band), 0., 1.)
        self.rest = np.where(active, target-np.clip(err, -band, band)*(1.-scale), self.q)
        trial = self.plan(self.rest, actual, active, dt, self.wrist_order(tracking))
        trial = np.where(active, trial, self.q)
        # Nonlinear feasibility check at half and full step. Never accept a
        # new violation. If already in contact only allow separation.
        existing = None
        blocked = False
        for _ in range(4):
            unsafe = set()
            for sample in (trial, .5*(self.q+trial)):
                bad = self.robot.near(sample)
                if bad:
                    if existing is None:
                        existing = self.robot.near(self.q)
                    unsafe.update(k for k, gap in bad.items() if gap < existing.get(k, 0.))
                if unsafe:
                    break
            if not unsafe:
                break
            # Freeze closing drives only and recheck the entire robot.
            blocked = True
            step = trial-self.q
            for k in unsafe:
                if k in self.contacts:
                    normal = self.contacts[k][1]
                    step[normal*step < -1e-10] = 0.
            trial = self.q+step*.5
        else:
            trial = self.q
        if blocked:
            self.u.fill(0.)
        self.prev = trial-self.q
        self.q = trial
        return trial, blocked
