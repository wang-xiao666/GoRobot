"""Causal constraints on shoulder-relative observations in torso axes."""
import cv2
import numpy as np


def swing(a, b):
    """Parallel transport by the shortest rotation between unit directions."""
    cross = np.cross(a, b)
    cosine = a @ b
    if cosine < -.9999:
        return None
    sine = np.linalg.norm(cross)
    if sine < 1e-8:
        return np.eye(3)
    return cv2.Rodrigues(cross*(np.arctan2(sine, cosine)/sine))[0]


class ArmPrior:
    def __init__(self, cfg):
        self.flex = np.radians(float(cfg.get("max_flex_deg", 150)))
        self.straight = np.radians(float(cfg.get("plane_lock_deg", 12)))
        self.swivel = np.radians(float(cfg.get("plane_speed_deg_s", 240)))
        self.wrist = np.radians(float(cfg.get("wrist_cone_deg", 95)))
        self.jump = np.radians(float(cfg.get("palm_jump_deg", 105)))
        if not (0 < self.straight < self.flex <= np.radians(160)
                and 0 < self.swivel < np.inf and 0 < self.wrist < np.pi
                and 0 < self.jump < np.pi):
            raise ValueError("Invalid human arm prior")
        self.reset()

    def reset(self):
        self.axis = self.pole = self.forearm = self.palm = None
        self.plane_stamp = self.palm_stamp = 0
        self.opposite = None
        self.pending = None

    def verify_plane(self, pole, stamp):
        """Require three observations of the same new side before swivelling."""
        count = 1
        if self.opposite is not None:
            last, when, votes = self.opposite
            if stamp-when < 90000 and last @ pole > np.cos(np.radians(25)):
                count += votes
        self.opposite = pole, stamp, count
        return count >= 3

    def constrain(self, body, stamp, predicted, info):
        """Preserve reach and bone lengths when correcting elbow swivel."""
        wrist, elbow = body
        a, b, reach = np.linalg.norm([elbow, wrist-elbow, wrist], axis=1)
        if min(a, b, reach) < 1e-5:
            return None
        axis = wrist/reach
        along = elbow @ axis
        transverse = elbow-along*axis
        radius = np.linalg.norm(transverse)
        bend = np.arccos(np.clip(elbow @ (wrist-elbow)/(a*b), -1., 1.))
        observed = transverse/radius if radius > 1e-6 else None
        pole = observed
        dt = (stamp-self.plane_stamp)*1e-6
        if self.pole is not None and 0 < dt < .2:
            move = swing(self.axis, axis)
            if move is not None:
                previous = move @ self.pole
                if observed is None or bend <= self.straight:
                    pole = previous
                    info["plane_prior"] = "LOCKED"
                    if not predicted:
                        self.opposite = None
                else:
                    change = np.arctan2(axis @ np.cross(previous, observed), previous @ observed)
                    # Close to extension, millimetres of elbow noise can
                    # reverse the plane. Admit swivel progressively.
                    trust = min(1., (bend-self.straight)/np.radians(18))
                    limit = self.swivel*min(dt, .08)*trust
                    reversed_plane = abs(change) > np.radians(120)
                    if not predicted and (not reversed_plane or trust < 1.):
                        self.opposite = None
                    if (reversed_plane and
                            (predicted or trust < 1. or not self.verify_plane(observed, stamp))):
                        pole = previous
                        info["plane_prior"] = "VERIFY"
                    elif abs(change) > limit:
                        pole = cv2.Rodrigues(axis*np.copysign(limit, change))[0] @ previous
                        info["plane_prior"] = "LIMITED"
        if pole is None:
            return body if bend <= self.flex else None
        if not predicted and (bend > self.straight or info.get("plane_prior") == "LOCKED"):
            self.pole, self.axis, self.plane_stamp = pole, axis, stamp
        if bend > self.flex:
            # Expand a too-short reach along its ray, preserving both bones.
            reach = np.sqrt(a*a+b*b+2*a*b*np.cos(self.flex))
            along = (a*a+reach*reach-b*b)/(2*reach)
            radius = np.sqrt(max(0., a*a-along*along))
            info["flex_prior"] = "LIMITED"
        elif "plane_prior" not in info:
            return body
        return np.array([reach*axis, along*axis+radius*pole])

    def check_palm(self, frame, body, stamp, info):
        """Check rotation relative to the moving forearm, leaving fingers independent."""
        lower = body[0]-body[1]
        length = np.linalg.norm(lower)
        if length < 1e-5:
            return None
        direction = lower/length
        y = frame[:, 1]
        deviation = np.arccos(np.clip(direction @ y, -1., 1.))
        if deviation > self.wrist:
            normal = np.cross(y, direction)
            size = np.linalg.norm(normal)
            if size < .15:
                info["wrist_prior"] = "REVERSED"
                return None
            frame = cv2.Rodrigues(normal*((deviation-self.wrist)/size))[0] @ frame
            info["wrist_prior"] = "CONE"
        dt = (stamp-self.palm_stamp)*1e-6
        if self.palm is not None and 0 < dt < .2:
            move = swing(self.forearm, direction)
            if move is not None:
                change = np.linalg.norm(cv2.Rodrigues(frame @ (move @ self.palm).T)[0])
                if change > self.jump + np.radians(240)*min(dt, .08):
                    # A single inversion of the palm normal must not advance
                    # the rotation filter. Confirm a deliberate fast turn.
                    confirmed = False
                    if self.pending is not None:
                        old, when = self.pending
                        confirmed = (stamp-when < 90000 and
                                     np.trace(old.T @ frame) > 1+2*np.cos(np.radians(25)))
                    if not confirmed:
                        self.pending = frame, stamp
                        info["wrist_prior"] = "VERIFY"
                        return move @ self.palm
                    info["wrist_prior"] = "CONFIRMED"
        self.pending = None
        self.forearm, self.palm, self.palm_stamp = direction, frame, stamp
        return frame
