"""Per-bone observation fusion and bounded, causal delay compensation."""
import numpy as np

from .memory import bones, endpoints


def estimate(memory, body, previous, confidence, stamp, latency_us, max_lead_ms, info):
    """Read the last accepted posterior, never store an extrapolated measurement.

    Each bone uses the same scalar position/velocity covariance for its three
    axes. Measurement variance follows MotionMemory.update. Blend only poor
    measurements and only inside the innovation gate. Preserve observed lengths.
    """
    dt = (stamp-memory.stamp)*1e-6
    if previous is None or not .012 <= dt <= .09 or len(memory.window) < 3:
        return body
    measured = bones(body)
    lengths = np.linalg.norm(measured, axis=1)
    if min(lengths) < .08:
        return body
    predicted = memory.position + dt*memory.velocity
    innovation = measured-predicted
    prior_var = memory.uncertainty(stamp)**2
    noise_var = (.009/np.clip(confidence, .2, 1.))**2
    # Three components, so a score near one is expected under the model.
    score = np.sum(innovation**2, axis=1)/(3*(prior_var+noise_var))
    weight = np.clip((.70-np.asarray(confidence))/.5, 0., 1.) * noise_var/(noise_var+prior_var)
    weight *= np.clip((6.-score)/3., 0., 1.)
    correction = -weight[:, None]*innovation
    correction *= np.minimum(1., .012/np.maximum(np.linalg.norm(correction, axis=1), 1e-9))[:, None]
    info["innovation_score"] = score.round(3).tolist()
    info["prior_weight"] = weight.round(3).tolist()

    if max_lead_ms and 0 < latency_us <= 90000:
        # Extrapolate tangential movement only when the latest displacement
        # agrees with the *previous* velocity. A stop or reversal cancels it.
        direction = measured/lengths[:, None]

        def tangent(v):
            return v-direction*np.sum(direction*v, axis=1)[:, None]

        velocity = tangent(memory.velocity)
        recent = tangent((measured-bones(previous))/dt)
        speed = np.linalg.norm(velocity, axis=1)
        observed = np.linalg.norm(recent, axis=1)
        agreement = np.sum(velocity*recent, axis=1)/np.maximum(speed*observed, 1e-9)
        stable = np.clip((agreement-.80)/.18, 0., 1.)*np.clip((np.minimum(speed, observed)-.09)/.16, 0., 1.)
        stable *= np.clip((3.-score)/2., 0., 1.)
        # Evaluate uncertainty at the intended execution time, per segment.
        horizon = min(max_lead_ms*.001, latency_us*1e-6)
        sigma = memory.uncertainty(stamp+round(horizon*1e6))
        trust = np.clip((.045-sigma)/.025, 0., 1.)*np.clip((np.asarray(confidence)-.45)/.3, 0., 1.)
        lead = np.minimum(horizon*trust*stable, .010/np.maximum(speed, 1e-9))
        correction += lead[:, None]*velocity
        info["lead_ms"] = (1000*lead).round(2).tolist()
    if not correction.any():
        return body
    segments = measured+correction
    return endpoints(segments*(lengths/np.linalg.norm(segments, axis=1))[:, None])
