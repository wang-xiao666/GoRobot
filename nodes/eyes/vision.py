"""RGB-only metrology. No MuJoCo objects, instance IDs or task metadata."""

from dataclasses import dataclass

import cv2
import numpy as np

from .optics import BEAD, CENTER, CLOCK_R, CLOCK_SIZE, FIELD, HEIGHT, INDEX, RIGHT, UP

cv2.setNumThreads(1)


def unit(v):
    return v / np.linalg.norm(v)


def pixels(xyz, up, scale):
    d = xyz - CENTER
    return np.array([d @ RIGHT + FIELD / 2, HEIGHT / 2 - d @ up]) * scale - 0.5


def fit_circle(c, scale):
    (x, y), rad = cv2.minEnclosingCircle(c)
    radius = BEAD * scale - 0.55
    if abs(rad - radius) > 2:
        raise ValueError("occluded collar")
    p = c.reshape(-1, 2).astype(float)
    center = np.array([x, y])
    for _ in range(2):
        d = p - center
        length = np.sqrt(np.sum(d * d, axis=1))
        ok = np.abs(length - radius) < 1.15
        if ok.sum() < radius * 2.2:
            raise ValueError("incomplete collar")
        u = d[ok] / length[ok, None]
        center += np.linalg.solve(u.T @ u, u.T @ (length[ok] - radius))
    return center


def locate(im):
    scale = im.shape[1] / FIELD
    mask = cv2.inRange(im, (142, 0, 142), (255, 123, 255))
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    keep = [
        fit_circle(c, scale)
        for c in contours
        if cv2.contourArea(c) > 1.25 * (scale * BEAD) ** 2
    ]
    if len(keep) != 4:
        raise ValueError("missing collars")
    pts = (np.array(sorted(keep, key=lambda p: p[0])) + 0.5) / scale
    return pts - [FIELD / 2, HEIGHT / 2]


def read_index(frames, centers, axes):
    # Fit the phase of four distinct dots on a passive output ring.
    colors = [(1, 1, 0), (0, 1, 0), (0, 1, 1), (1, 0, 0)]
    ring = centers[1] + INDEX * axes[:, 1]
    lhs = []
    rhs = []
    for im, up in zip(frames, UP):
        scale = im.shape[1] / FIELD
        at = pixels(ring, up, scale)
        crop = np.floor(at - 18 * scale).astype(int)
        x, y = crop
        roi = im[y : y + int(36 * scale), x : x + int(36 * scale)]
        if roi.shape[:2] != (int(36 * scale),) * 2:
            raise ValueError("rotary marker outside camera")
        v = unit(up - (up @ axes[:, 1]) / axes[1, 1] * RIGHT)
        a, b = v @ axes[:, 0], v @ axes[:, 2]
        for color, coord in zip(colors, [(a, -b), (b, a), (-a, b), (-b, -a)]):
            mask = cv2.inRange(
                roi,
                tuple(c * 175 for c in color),
                tuple(255 if c else 75 for c in color),
            )
            m = cv2.moments(mask, True)
            if (
                not 2.5 * (CLOCK_SIZE * scale) ** 2
                < m["m00"]
                < 3.6 * (CLOCK_SIZE * scale) ** 2
            ):
                continue
            p = crop + np.array([m["m10"], m["m01"]]) / m["m00"]
            dot = (p - at) / scale
            lhs.append(coord)
            rhs.append((dot[0] * (v @ RIGHT) - dot[1] * (v @ up)) / CLOCK_R)
    if len(lhs) < 2:
        raise ValueError("rotary marker missing")
    z, _, rank, _ = np.linalg.lstsq(lhs, rhs, rcond=None)
    if (
        rank < 2
        or abs(np.linalg.norm(z) - 1) > 0.035
        or np.max(abs(lhs @ z - rhs)) > 0.025
    ):
        raise ValueError("rotary readout")
    return np.arctan2(z[1], z[0])


@dataclass
class Pose:
    grips: np.ndarray
    axes: np.ndarray
    roll: float


def measure(frames, axes=None):
    if len(frames) != 2 or any(
        f.ndim != 3 or f.shape[2] != 3 or f.shape[0] * FIELD != f.shape[1] * HEIGHT
        for f in frames
    ):
        raise ValueError("invalid stereo pair")
    a, b = map(locate, frames)
    if np.max(np.abs(a[:, 0] - b[:, 0])) > 0.16:
        raise ValueError("inconsistent cameras")
    beads = np.column_stack([b[:, 1], (a[:, 0] + b[:, 0]) / 2, -a[:, 1]]) + CENTER
    if axes is None:
        ny = unit(beads[1] - beads[0] + beads[3] - beads[2])
        nz = unit(np.cross([1, 0, 0], ny))
        axes = np.column_stack([np.cross(ny, nz), ny, nz])
    centers = (
        np.stack([beads[2:].mean(axis=0), beads[:2].mean(axis=0)])
        + np.array([[INDEX], [-INDEX]]) * axes[:, 1]
    )
    return Pose(centers, axes, read_index(frames, centers, axes))


def inspect_part(frames, pose):
    widths = []
    spectra = []
    # Rectify two narrow strips along the observed rod. Sample in physical mm.
    t = np.linspace(132.0, 172.0, 321)
    q = np.linspace(-11.0, 11.0, 221)
    for im, up in zip(frames, UP):
        scale = im.shape[1] / FIELD
        h = pose.grips[1]
        a = pixels(h, up, scale)
        delta = pixels(h + pose.axes[:, 1], up, scale) - a
        perp = unit(np.array([-delta[1], delta[0]]))
        xy = a + delta * t[:, None, None] + perp * q[None, :, None] * scale
        rgb = cv2.remap(im, xy.astype(np.float32), None, cv2.INTER_LINEAR)
        stripe = rgb[:, 100:121, 1].mean(axis=1)
        spectra.append(
            abs(np.fft.rfft((stripe - stripe.mean()) * np.hanning(len(t)), n=4096))
        )
        # Smooth metal has a well-defined silhouette against the matte backing.
        widths.append(np.median((rgb[:, :, 0] > 98).sum(axis=1)) * 0.1)
    spectrum = np.mean(spectra, axis=0)
    freqs = np.fft.rfftfreq(4096, t[1] - t[0])
    band = (freqs > 0.34) & (freqs < 0.85)
    peak = np.argmax(spectrum * band)
    amplitude = spectrum[peak] * 4 / len(t)
    diameter = np.mean(widths)
    if amplitude > 13:
        return "thread", 0.0, 1 / freqs[peak], amplitude
    if not 5.5 < diameter < 19.0 or abs(widths[0] - widths[1]) > 0.35:
        raise ValueError("cannot identify shank")
    return "shaft", diameter, 0.0, amplitude
