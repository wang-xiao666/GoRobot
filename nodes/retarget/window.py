"""Causal fixed-window nonlinear least squares on torso-relative arm poses."""
from collections import deque

import numpy as np


class ArmGraph:
    """Six coordinates per frame (wrist and elbow). No look-ahead buffer."""
    def __init__(self):
        self.history = deque(maxlen=6)

    def reset(self):
        self.history.clear()

    def update(self, body, stamp, confidence, source, info):
        h = self.history
        if h and (not 12000 <= stamp-h[-1][0] <= 95000 or h[-1][1] != source):
            h.clear()
        quality = np.maximum(.20, [min(confidence), confidence[0]])
        sigma = (.014 if source == "MODEL" else .008)/quality
        h.append((stamp, source, body.copy(), sigma))
        n = len(h)
        if n < 3:
            return body
        obs = np.stack([a[2] for a in h])
        dt = np.diff([a[0] for a in h])*1e-6
        noise = np.stack([a[3] for a in h])
        # Integrated acceleration residual for non-uniform camera intervals.
        v = np.diff(np.eye(n), axis=0)/dt[:, None]
        accel = np.diff(v, axis=0)/(.5*(dt[:-1]+dt[1:]))[:, None]
        speed = np.linalg.norm(obs[-1]-obs[-2], axis=1).max()/dt[-1]
        scale = 5.+15.*min(1., speed/.65)
        motion = np.kron(accel.T @ accel/scale**2, np.eye(6))
        links = np.array([[0., 1.], [1., -1.]])
        seg = links @ obs
        lengths = np.median(np.linalg.norm(seg, axis=2), axis=0)
        if min(lengths) < .07:
            return body
        x = obs.copy()
        index = np.arange(6*n).reshape(n, 6)
        for _ in range(2):
            # Huber reweighting of observation factors. The two bone factors
            # share the elbow and therefore couple the wrist and elbow blocks.
            residual = np.linalg.norm(x-obs, axis=2)
            w = np.repeat(1./(noise*np.maximum(noise, residual/2.)), 3, axis=1)
            b = links @ x
            direction = b/np.maximum(np.linalg.norm(b, axis=2, keepdims=True), 1e-6)
            j = (links[None, :, :, None]*direction[:, :, None, :]).reshape(n, 2, 6)/.018
            lhs = motion.copy()
            lhs[index, index] += w
            lhs[index[:, :, None], index[:, None, :]] += j.transpose(0, 2, 1) @ j
            rhs = w*obs.reshape(n, 6) + j.transpose(0, 2, 1) @ (lengths/.018)
            x = np.linalg.solve(lhs, rhs.ravel()).reshape(n, 2, 3)
        # Bound the graph's influence on the existing outlier/prior pipeline.
        delta = x[-1]-body
        info["window_frames"] = n
        return body+delta*min(1., .018/max(1e-9, np.linalg.norm(delta, axis=1).max()))
