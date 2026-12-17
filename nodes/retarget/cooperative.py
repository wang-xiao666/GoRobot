"""One constrained Gauss-Newton step on a pair of wrist-centred URDF chains."""
import cv2
import numpy as np

from .human import SIDES


def log_rotation(r):
    return cv2.Rodrigues(r)[0].ravel()


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def box_step(a, b, low, high):
    """Projected gradient on a damped quadratic with a bounded iteration cost."""
    h = a.T @ a + .12**2*np.eye(len(low))
    g = a.T @ b
    # Maximum absolute row sum bounds the largest eigenvalue of H.
    step = 1./np.max(np.sum(abs(h), axis=1))
    x = np.zeros_like(g)
    for _ in range(24):
        x = np.clip(x + step*(g-h @ x), low, high)
    return x


def palm_pose(fk, offset):
    wrist, rotation, _, jac = fk
    r = rotation @ offset
    return wrist+r, rotation, jac[:3]-skew(r) @ jac[3:6], jac[3:6]


def relative(left, right):
    """Left palm in right palm coordinates, including the moving base term."""
    p, u, jp, ju = left
    q, v, jq, jv = right
    linear = v.T @ np.hstack((jp, skew(p-q) @ jv-jq))
    angular = v.T @ np.hstack((ju, -jv))
    return v.T @ (p-q), v.T @ u, linear, angular


def eligible(state):
    return (state.get("pair_weight", 0.) > .10 and "palm_delta_m" in state and
            state.get("fit") == "RAW" and state["arm"] and state["palm"] and state["hand"] and
            "palm_error_deg" in state and state["source"] in ("FUSED", "DEPTH", "MODEL") and
            not any(k in state for k in ("arm_recovered_ms", "reacquired_ms", "wrist_prior",
                                         "plane_prior", "flex_prior")))


def refine(pair, tracking):
    """Commit both corrections or neither. The original IK remains the fallback."""
    states = [tracking[k] for k in SIDES]
    if not all(eligible(x) and x["shoulder_sigma"] > .10 for x in states):
        return
    # The arm's source can be MODEL even with two reliable RGB-D palm
    # centres. Keep the old quiet response when both arm depths are absent.
    model = any(x["source"] == "MODEL" for x in states)
    if all(x["source"] == "MODEL" for x in states):
        return
    sides = pair.left, pair.right
    desired = [s.pending[3] for s in sides]
    if any(r is None for r in desired):
        return
    if all(x["wrist_error_m"] < .003 and x["palm_error_deg"] < 2. for x in states):
        return
    base = [s.arm.forward(s.arm.q, s.anatomy.wrist) for s in sides]
    palms = [palm_pose(f, offset) for f, offset in zip(base, pair.offsets)]
    delta, rotation, jt, jr = relative(*palms)
    # Use the already rate-limited and reach/clearance-adjusted targets.
    targets = [s.pending[0]+r @ offset for s, r, offset in zip(sides, desired, pair.offsets)]
    goal = desired[1].T @ (targets[0]-targets[1])
    goal_rot = desired[1].T @ desired[0]
    dp, dr = goal-delta, log_rotation(goal_rot @ rotation.T)
    t0, r0 = np.linalg.norm(dp), np.linalg.norm(dr)
    if (t0 < .008 and r0 < .08) or t0 > .20 or r0 > 1.3:
        return
    # Independent angular controllers still select the IK branch. The QP can
    # only spend the remainder of this frame's motion and rolling budgets.
    sigma = max(max(x.get("segment_sigma_m", [.018])) for x in states)
    trust = min(x["pair_weight"] for x in states)*min(1., .013/max(sigma, 1e-6))
    if model:
        trust *= .45
    # Convert angular error to metres (10 degrees is about 20 mm).
    turn = .16 if all(x["palm_depth"] for x in states) else .115
    n = len(sides[0].arm.q)
    absolute = np.zeros((18, jt.shape[1]))
    low, high = [], []
    for i, (s, f) in enumerate(zip(sides, base)):
        initial, lo, hi, budget = s.shoulder_ik.proposal
        used = s.arm.q-initial
        radius = np.radians(1.2)*trust
        low.append(np.maximum(-radius, np.maximum(lo, -budget)-used))
        high.append(np.minimum(radius, np.minimum(hi, budget)-used))
        cols = slice(None, n) if i == 0 else slice(n, None)
        absolute[9*i:9*i+9, cols] = f[3]*np.repeat([.85, .12, .55], 3)[:, None]
    a = np.vstack((jt, turn*jr, absolute))
    b = np.r_[dp, turn*dr, np.zeros(18)]
    change = box_step(a, b, np.concatenate(low), np.concatenate(high))
    if not np.isfinite(change).all() or np.max(abs(change)) < 1e-6:
        return
    # Scale the common step so reducing the relative error cannot demand
    # a large simultaneous displacement of either hand.
    scale = 1.
    for s, f, step in zip(sides, base, (change[:n], change[n:])):
        jac = f[3]
        scale = min(scale, .003/max(1e-9, np.linalg.norm(jac[:3] @ step)),
                    .008/max(1e-9, np.linalg.norm(jac[3:6] @ step)),
                    .010/max(1e-9, abs(step[s.anatomy.index])))
    change *= scale
    q = [s.arm.q+d for s, d in zip(sides, (change[:n], change[n:]))]
    after = [s.arm.forward(v, s.anatomy.wrist) for s, v in zip(sides, q)]
    new = [palm_pose(f, offset) for f, offset in zip(after, pair.offsets)]
    pos, rot, _, _ = relative(*new)
    t1, r1 = np.linalg.norm(goal-pos), np.linalg.norm(log_rotation(goal_rot @ rot.T))
    human = np.asarray(states[0]["palm_delta_m"])

    def measured_error(p):
        return np.linalg.norm(p[0][0]-p[1][0]-human)

    def gap(fk):
        return np.linalg.norm(fk[0][0]-fk[1][0])

    # Exact FK checks protect clearance, absolute tracking and both relative
    # components, even if the local linearisation was poor.
    if (measured_error(new) > measured_error(palms)+.0002 or
            gap(after) < min(pair.clearance, gap(base))-1e-8 or
            t1 > t0 or r1 > r0 or
            np.hypot(t1, turn*r1) >= np.hypot(t0, turn*r0)-.0001):
        return
    updates = []
    for s, x, f, v in zip(sides, states, after, q):
        wrist, r, elbow, _ = f
        goal_w, goal_e, _, target, _ = s.pending
        an = s.anatomy
        i = an.index
        flex = float(np.degrees(an.sign*(v[i]-an.straight)))
        werr = float(np.linalg.norm(wrist-goal_w))
        angle = float(np.degrees(np.linalg.norm(log_rotation(target @ r.T))))
        if (werr > x["wrist_error_m"]+.003 or angle > x["palm_error_deg"]+.5 or
                abs(flex-x["target_flex_deg"]) > abs(x["command_flex_deg"]-x["target_flex_deg"])+.6):
            return
        u, d = elbow-an.shoulder, goal_e-an.shoulder
        swing = np.arccos(np.clip(u @ d/(np.linalg.norm(u)*np.linalg.norm(d)), -1., 1.))
        dq = v-s.shoulder_ik.proposal[0]
        updates.append(dict(wrist_error_m=werr, palm_error_deg=angle, command_flex_deg=flex,
                            shoulder_error_deg=float(np.degrees(swing)),
                            max_step_deg=float(np.degrees(max(abs(dq)))),
                            pair_qp=True, pair_error_mm=[1000*t0, 1000*t1],
                            pair_error_deg=np.degrees([r0, r1]).tolist()))
    for s, x, v, metrics in zip(sides, states, q, updates):
        ik = s.shoulder_ik
        dq = v-ik.proposal[0]
        s.arm.q = v
        s.arm.velocity = dq/s.pending[4]
        ik.travel[-1] = (ik.elapsed, abs(dq))
        x.update(metrics)
