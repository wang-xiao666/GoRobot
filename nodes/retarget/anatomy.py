"""Absolute shoulder, elbow and wrist goals for a two-segment arm."""
import cv2
import numpy as np

from .human import unit
from .filters import alpha
from .kinematics import bounded_step, vector


def palm_basis(cfg):
    # Columns are index-minus-little, wrist-to-knuckles and their normal,
    # expressed in the configured tool frame.
    y = unit(vector(cfg["forward"]))
    z = unit(np.cross(vector(cfg["index_side"]), y))
    return np.column_stack((np.cross(y, z), y, z))


class Anatomy:
    def __init__(self, arm, cfg, max_flex_deg=None):
        self.wrist = cfg["wrist"]
        self.index = arm.names.index(cfg["flexion_joint"])
        self.sign = cfg["bend_sign"]
        self.straight_band = np.radians(cfg.get("straight_deg", 8))
        self.mono_band = np.radians(cfg.get("mono_straight_deg", cfg.get("straight_deg", 8)))
        if self.sign not in (-1, 1) or not 0 <= self.straight_band <= self.mono_band < np.pi/4:
            raise ValueError("Invalid hinge direction or straightening threshold")
        links = [part[-1] for part in arm.parts]
        if not links.index(cfg["shoulder"]) < links.index(arm.elbow) < links.index(self.wrist):
            raise ValueError("Expected shoulder, elbow, wrist in chain order")
        # Obtain lengths, joint axis and zero offset from the actual URDF.
        # A mechanical zero can have a small dogleg between joint centres.
        zero = np.zeros_like(arm.q)
        self.shoulder, _, _, js = arm.forward(zero, cfg["shoulder"])
        wrist, _, elbow, jac = arm.forward(zero, self.wrist)
        upper, lower = elbow-self.shoulder, wrist-elbow
        axis = jac[3:6, self.index]
        if (np.linalg.norm(js[:3]) > 1e-6 or np.linalg.norm(jac[6:, self.index]) > 1e-6 or
                not np.isclose(np.linalg.norm(axis), 1) or
                max(abs(axis @ unit(upper)), abs(axis @ unit(lower))) > 1e-3):
            raise ValueError("Expected a fixed shoulder centre and planar elbow hinge")
        self.lengths = np.linalg.norm(upper), np.linalg.norm(lower)
        self.straight = -np.arctan2(axis @ np.cross(upper, lower), upper @ lower)
        if not arm.low[self.index] <= self.straight <= arm.high[self.index]:
            raise ValueError("Straight hinge pose outside limits")
        # Restrict both IK paths and bimanual adjustments to the flexion
        # side of geometric extension. URDF joint zero can differ from it.
        if max_flex_deg is not None:
            i = self.index
            end = self.straight + self.sign*np.radians(max_flex_deg)
            arm.low[i] = max(arm.low[i], min(self.straight, end))
            arm.high[i] = min(arm.high[i], max(self.straight, end))
            if arm.low[i] >= arm.high[i] or not arm.low[i] <= arm.q[i] <= arm.high[i]:
                raise ValueError("Elbow home or bend direction outside anatomical limits")

    def targets(self, wrist, elbow, arm, state, evidence):
        u, v = unit(elbow), unit(wrist-elbow)
        raw = np.arccos(np.clip(u @ v, -1, 1))
        # Smooth transition from full extension to direct angle tracking.
        band = self.straight_band + evidence*(self.mono_band-self.straight_band)
        ratio = min(1., max(0., raw / band - 1)) if band else 1.
        state["extension_band_deg"] = float(np.degrees(band))
        angle = raw * ratio
        i = self.index
        target = self.straight + self.sign * angle
        limited = np.clip(target, arm.low[i], arm.high[i])
        bend = abs(limited - self.straight)
        if abs(raw - bend) > 1e-7:
            # Preserve shoulder-to-wrist direction while correcting the bend.
            a, b = self.lengths
            direction = unit(a*u + b*v)
            if bend < 1e-7:
                u = v = direction
            else:
                tangent = unit(v - direction * (direction @ v))
                phi = np.arctan2(b*np.sin(bend), a+b*np.cos(bend))
                u = direction*np.cos(phi) - tangent*np.sin(phi)
                v = direction*np.cos(bend-phi) + tangent*np.sin(bend-phi)
        e = self.shoulder + self.lengths[0]*u
        w = e + self.lengths[1]*v
        state.update(human_flex_deg=float(np.degrees(raw)), target_flex_deg=float(np.degrees(bend)),
                     wrist_goal_m=w.tolist(), clipped=bool(limited != target))
        return w, e, (i, limited)


class ShoulderIK:
    """Decoupled rotational IK for a spherical shoulder, hinge and wrist."""

    def __init__(self, arm, anatomy, cfg):
        self.anatomy = anatomy
        i = anatomy.index
        self.upper = np.arange(i)
        self.distal = np.arange(i+1, len(arm.q))
        # Require an independent serial joint layout. Check that wrist
        # rotation leaves the wrist centre invariant, including off home.
        moving = [part for part in arm.parts if part[4] is not None]
        if (i != 3 or len(moving) != len(arm.q) or
                any(p[3] == "prismatic" or p[4] != (j, 1., 0.) for j, p in enumerate(moving))):
            raise ValueError("Shoulder IK needs three shoulder axes and independent rotary joints")
        for q in (arm.q, arm.q + np.linspace(.1, .4, len(arm.q))):
            _, _, elbow, jac = arm.forward(q, anatomy.wrist)
            expected = np.cross(jac[3:6, :i].T, elbow-anatomy.shoulder).T
            if (np.linalg.norm(jac[:3, i+1:]) > 1e-6 or
                    np.linalg.norm(jac[6:, :i]-expected) > 1e-6):
                raise ValueError("Shoulder IK requires fixed shoulder and wrist rotation centres")
        speeds = np.radians(vector(cfg["speed_deg_s"]))
        self.step = np.radians(float(cfg["max_step_deg"]))
        self.recovery_step = np.radians(float(cfg.get("recovery_step_deg", cfg["max_step_deg"])))
        self.quiet = np.radians(float(cfg.get("model_quiet_deg", 0.)))
        self.still_wrist = np.radians(float(cfg.get("still_wrist_deg", 0.)))
        self.quiet_hz = vector(cfg.get("model_quiet_hz", [.18, .10]), 2)
        if (not 0 < self.recovery_step <= np.pi or not 0 <= self.quiet < np.pi or
                not 0 <= self.still_wrist < np.pi or min(self.quiet_hz) <= 0):
            raise ValueError("Invalid recovery step or model smoothing range")
        if np.min(speeds) <= 0 or not 0 < self.step <= np.pi:
            raise ValueError("Invalid shoulder IK speed or step limit")
        arm.speed = np.minimum(arm.speed, np.repeat(speeds, [i, 1, len(self.distal)]))

        self.home = arm.q[:3].copy()
        self.window, degrees = vector(cfg.get("shoulder_budget", [.5, 75]), 2)
        if not .1 <= self.window <= 1. or not 0 < degrees <= 180:
            raise ValueError("Invalid shoulder motion budget")
        wrist_degrees = float(cfg.get("wrist_budget_deg", np.inf))
        if not wrist_degrees > 0:
            raise ValueError("Invalid wrist travel budget")
        self.budget = np.full_like(arm.q, np.inf)
        self.budget[self.upper] = np.radians(degrees)
        self.budget[self.distal] = np.radians(wrist_degrees)
        self.reset()
        _, tool, _, zero_jac = arm.forward(np.zeros_like(arm.q), anatomy.wrist)
        axes = zero_jac[3:6, :4].T
        z, y = axes[:2]
        self.basis = None
        if np.allclose(axes[:2], axes[2:], atol=1e-5) and abs(z@y) < 1e-5:
            self.basis = np.cross(y, z), y, z
        # A bounded orthogonal wrist has an unambiguous middle angle.
        # Infer its axes and the fixed tool offset from the URDF at zero.
        self.wrist_basis = None
        if len(self.distal) == 3:
            frame = zero_jac[3:6, self.distal[::-1]]
            middle = self.distal[1]
            if (np.allclose(frame.T @ frame, np.eye(3), atol=1e-5)
                    and np.linalg.det(frame) > 0
                    and -np.pi/2 < arm.low[middle] < arm.high[middle] < np.pi/2):
                self.wrist_basis = tool.T @ frame

    def reset(self):
        self.travel = []
        self.elapsed = 0.
        self.preferred = None
        self.votes = 0
        self.wrist_pending = None

    def wrist_target(self, arm, axes, orientation, dt):
        """Recover absolute angles when a local rotation step runs into a stop."""
        if self.wrist_basis is None:
            return None
        j = self.distal
        q = arm.q[j]
        z = axes[:, 0]
        y = cv2.Rodrigues(-z*q[0])[0] @ axes[:, 1]
        local = np.array([np.cross(y, z), y, z]) @ orientation @ self.wrist_basis
        target = np.array([np.arctan2(local[1, 0], local[0, 0]),
                           np.arctan2(-local[2, 0], np.hypot(local[0, 0], local[1, 0])),
                           np.arctan2(local[2, 1], local[2, 2])])
        bounded = np.clip(target, arm.low[j], arm.high[j])
        # Near gimbal lock, or for unreachable orientations, let the local
        # least-squares solver distribute the residual among free joints.
        if abs(target[1]) > np.radians(80) or max(abs(target-bounded)) > np.radians(15):
            self.wrist_pending = None
            return None
        distance = max(abs(bounded-q))
        if distance > np.pi:
            # Crossing the +/-pi cut by a few degrees must never cause a
            # full revolution. Require sustained evidence for a long return.
            if distance > np.radians(255):
                self.wrist_pending = None
                return None
            if self.wrist_pending is None or max(abs(self.wrist_pending[0]-bounded)) > .45:
                self.wrist_pending = bounded, 0.
            self.wrist_pending = bounded, self.wrist_pending[1]+dt
            if self.wrist_pending[1] < .25:
                return None
        else:
            self.wrist_pending = None
        return bounded

    def branch(self, arm, jac, swing, desired, twist, trust):
        """Two equivalent decompositions of an orthogonal, symmetric shoulder."""
        if self.basis is None:
            return None
        x, y, z = self.basis
        rot = cv2.Rodrigues(desired*twist*trust)[0] @ cv2.Rodrigues(swing)[0]
        pole = rot @ jac[3:6, 2]
        hinge = rot @ jac[3:6, 3]
        tilt = np.arccos(np.clip(z@pole, -1., 1.))
        if tilt < .14:
            self.votes = 0
            return None
        yaw = np.arctan2(pole@y, pole@x)
        lateral = y*np.cos(yaw)-x*np.sin(yaw)
        roll = np.arctan2(pole@np.cross(lateral, hinge), lateral@hinge)
        options = np.array([[yaw, tilt, roll],
                            [yaw-np.copysign(np.pi, yaw), -tilt, roll-np.copysign(np.pi, roll)]])
        # Consider each equivalent angle on both sides of the +/-pi cut.
        # A small residual at a hard stop costs less than a full revolution.
        q = arm.q[:3]
        wraps = np.round((q-options)/(2*np.pi))
        candidates = np.stack((options, options+2*np.pi*wraps))
        limited = np.clip(candidates, arm.low[:3], arm.high[:3])
        cost = (abs(limited-q)*[1., .7, .8*trust] +
                abs(limited-self.home)*[.45, .18, .4*trust] +
                abs(limited-candidates)*[4., 4., 3.*trust])
        near = np.argmin(cost, axis=0)
        scores = np.min(cost, axis=0).sum(axis=1)
        best = int(np.argmin(scores))
        if self.preferred is None:
            self.preferred = best
        if best != self.preferred:
            self.votes += 1
            if self.votes < 3:
                # Keep solving locally. Following the old geometric branch
                # while waiting would drive away from a legitimate arm raise.
                return None
            self.preferred, self.votes = best, 0
        else:
            self.votes = 0
        best = self.preferred
        return limited[near[best], best, self.upper]

    @staticmethod
    def angular_step(axes, error, velocity, dt, prior, low, high, projector=None):
        # Dampen only poorly observable joint combinations. Near parallel
        # axes cannot amplify tiny motion into large opposite rotations.
        basis, values, vt = np.linalg.svd(axes, full_matrices=False)
        damping = .85 * np.maximum(0., 1.-(values/.32)**2)**2
        # Do not integrate a few degrees of persistent residual into slow,
        # opposing joint drift while holding a singular pose.
        if values[-1] < .06:
            weak = basis[:, -1]
            deadband = .045 * np.clip((.06-values[-1])/.025, 0., 1.)
            error = error - weak*np.clip(weak @ error, -deadband, deadband)
        if projector is not None:
            axes, error = projector @ axes, projector @ error
        n = len(velocity)
        a = np.vstack((axes, damping[:, None]*vt, prior*np.eye(n)))
        b = np.r_[error, np.zeros(len(values)), prior*.5*dt*velocity]
        dq = np.zeros(n)
        bounded_step(a, b, low, high, dq, np.arange(n))
        return dq, float(values[-1])

    def damp_model(self, dq, step, dt, cutoff):
        # Only attenuate small corrections. Open the filter as a group so
        # an intentional movement keeps its direction even at high FPS.
        span = min(self.quiet, .9*min(step))
        ratio = np.clip(2*max(abs(dq))/span-1., 0., 1.)
        gain = alpha(dt, cutoff)
        dq *= gain+(1.-gain)*ratio*ratio*(3.-2.*ratio)

    def solve(self, arm, goal, orientation, elbow, dt, weights, hinge, state):
        an = self.anatomy
        i, target = hinge
        target = np.clip(target, arm.low[i], arm.high[i])
        recovering = "arm_recovered_ms" in state or "reacquired_ms" in state
        limit = min(self.recovery_step, self.step) if recovering else self.step
        step = np.minimum(arm.speed*dt, limit)
        smooth = self.quiet and state.get("source") == "MODEL"
        low, high = np.maximum(arm.low-arm.q, -step), np.minimum(arm.high-arm.q, step)
        dq = np.zeros_like(arm.q)
        dq[i] = np.clip(target-arm.q[i], low[i], high[i])
        _, _, e, jac = arm.forward(arm.q, an.wrist)
        u, desired = unit(e-an.shoulder), unit(elbow-an.shoulder)
        axis = jac[3:6, i]*an.sign
        normal = np.cross(u, desired)
        size = np.linalg.norm(normal)
        swing = np.arctan2(size, u@desired) * (normal/size if size > 1e-8 else axis)
        # Measure bend-plane twist after aligning the upper arm. A straight
        # elbow has no reliable plane normal, so hold the axial joint then.
        bend = abs(target-an.straight)
        trust = np.clip((min(bend, np.pi-bend)-np.radians(5))/np.radians(25), 0., 1.)
        twist = 0.
        if trust > 0:
            moved = cv2.Rodrigues(swing)[0] @ axis
            wanted = unit(np.cross(desired, goal-elbow))
            twist = np.arctan2(desired @ np.cross(moved, wanted), moved@wanted)
        error = swing + desired*np.clip(twist, -.25, .25)*trust
        j = self.upper
        projector = None
        if trust < 1 and abs(jac[3:6, i-1] @ u) > .95:
            low[i-1] *= trust
            high[i-1] *= trust
            projector = np.eye(3)-(1-trust)*np.outer(u, u)
        dq[j], sigma = self.angular_step(jac[3:6, j], error, arm.velocity[j], dt,
                                        arm.continuity/an.lengths[0], low[j], high[j], projector)
        reference = self.branch(arm, jac, swing, desired, twist, trust)
        if reference is not None:
            delta = reference-arm.q[:3]
            weight = np.clip((abs(reference[1])-.14)/.22, 0., 1.)
            dq[:3] += weight*(np.clip(delta, low[:3], high[:3])-dq[:3])
        if smooth and not state.get("directed_motion"):
            self.damp_model(dq[:i+1], step[:i+1], dt, self.quiet_hz[0])
        self.elapsed += dt
        while self.travel and self.travel[0][0] <= self.elapsed-self.window+1e-9:
            self.travel.pop(0)
        remaining = np.maximum(0., self.budget-sum(x[1] for x in self.travel))
        state["shoulder_limited"] = bool(np.any(abs(dq[:3]) > remaining[:3]))
        dq[:3] = np.clip(dq[:3], -remaining[:3], remaining[:3])
        state["shoulder_branch"] = self.preferred
        p, r, e, jac = arm.forward(arm.q+dq, an.wrist)
        # Wrist orientation has no authority over shoulder or elbow axes.
        j = self.distal
        if orientation is not None and weights[3] and len(j):
            error = cv2.Rodrigues(orientation @ r.T)[0].ravel()
            axes = jac[3:6, j]
            absolute = self.wrist_target(arm, axes, orientation, dt)
            if absolute is not None and np.linalg.norm(error) > np.radians(30):
                dq[j] = np.clip(absolute-arm.q[j], low[j], high[j])
                state["wrist_ik"] = "ABSOLUTE"
            else:
                dq[j], _ = self.angular_step(axes, error, arm.velocity[j], dt,
                                             arm.continuity/weights[3], low[j], high[j])
                state["wrist_ik"] = "LOCAL"
            if smooth and not state.get("palm_motion") and not state.get("directed_motion"):
                # A small persistent IK residual can move the wrist for
                # seconds after the measured palm has stopped. Suppress it
                # before damping, never a speed-limited tracking step.
                if (self.still_wrist and state.get("pose_still") and state.get("palm_still")
                        and not state.get("crossing")):
                    band = min(self.still_wrist, .4*min(step[j]))
                    if band > 0:
                        dq[j] -= np.clip(dq[j], -band, band)*np.clip(2.-abs(dq[j])/band, 0., 1.)
                self.damp_model(dq[i+1:], step[i+1:], dt, self.quiet_hz[1])
            state["wrist_limited"] = bool(np.any(abs(dq[j]) > remaining[j]))
            dq[j] = np.clip(dq[j], -remaining[j], remaining[j])
            for axis, delta in zip(axes.T[::-1], dq[j][::-1]):
                r = cv2.Rodrigues(axis*delta)[0] @ r
            state["palm_error_deg"] = float(np.degrees(np.linalg.norm(cv2.Rodrigues(orientation @ r.T)[0])))
        else:
            self.wrist_pending = None
        self.proposal = arm.q, low, high, remaining
        self.travel.append((self.elapsed, abs(dq)))
        arm.velocity = dq/dt
        arm.q = np.clip(arm.q+dq, arm.low, arm.high)
        state.update(shoulder_sigma=sigma, shoulder_error_deg=float(np.degrees(
            np.arccos(np.clip(unit(e-an.shoulder)@desired, -1., 1.)))),
            max_step_deg=float(np.degrees(max(abs(dq)))))
        return float(np.linalg.norm(goal-p))
