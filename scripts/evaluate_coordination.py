"""Compare URDF command FK to a common reference on all close-hand samples."""
import argparse
from pathlib import Path
import time

import numpy as np

from nodes.retarget.human import SIDES
from nodes.retarget.mapper import ALGORITHMS, Mapper
from scripts.evaluate_skeleton import timed_samples


def errors(model, target, rotation):
    p, r = [], []
    for name, offset in zip(SIDES, model.pair.offsets):
        side = model.sides[name]
        w, tool, _, _ = side.arm.forward(side.arm.q, side.anatomy.wrist)
        p.append(w+tool @ offset)
        r.append(tool)
    residual = rotation.T @ r[1].T @ r[0]
    angle = np.arccos(np.clip((np.trace(residual)-1)/2, -1., 1.))
    return 1000*np.linalg.norm(p[0]-p[1]-target), np.degrees(angle)


def compare(path, algorithm):
    models = [Mapper("config/retarget/aviator.yaml", mode) for mode in ("classic", algorithm)]
    durations, samples = [], []
    lost = gained = near = corrected = 0
    for _, msg in timed_samples(path, models[0].camera):
        results, costs = [], []
        for m in models:
            start = time.perf_counter()
            results.append(m.process(msg, msg["sample_mono_us"]+25000, "replay"))
            costs.append((time.perf_counter()-start)*1000)
        if not any(results):
            continue
        if not all(results):
            raise ValueError("Frame rejection differs between modes")
        durations.append(costs)
        first, second = [r["tracking"] for r in results]
        for name in SIDES:
            for group in ("arm", "hand"):
                lost += first[name][group] and not second[name][group]
                gained += second[name][group] and not first[name][group]
        if not all(first[k].get("pair_weight", 0.) > .10 for k in SIDES):
            continue
        near += 1
        if not all(second[k]["arm"] and second[k]["palm"] and second[k]["hand"] for k in SIDES):
            continue
        corrected += bool(second["left"].get("pair_qp"))
        l, r = [models[0].sides[k].pending[3] for k in SIDES]
        target = np.array(first["left"]["palm_delta_m"])
        samples.append([errors(m, target, r.T @ l) for m in models])
    print(path.parent.name, "frames", len(durations), "arm/hand lost/gained", lost, gained,
          "paired / near", len(samples), near, "QP", corrected)
    if not durations:
        raise ValueError("No valid camera samples")
    for i, model in enumerate(models):
        print(model.algorithm, "mapping ms P50/P95", np.round(np.percentile(durations, [50, 95], axis=0)[:, i], 3))
        if samples:
            x = np.asarray(samples)[:, i]
            print("  relative palm position mm / rotation deg, mean", x.mean(axis=0).round(3),
                  "P95", np.percentile(x, 95, axis=0).round(3))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("frames", type=Path, nargs="+")
    cli.add_argument("--algorithm", choices=ALGORITHMS[1:], default="advanced")
    args = cli.parse_args()
    if args.algorithm == "horizon":
        cli.error("Asynchronous IK requires simulation feedback. Use tests.replay_flips --simulate")
    for path in args.frames:
        compare(path, args.algorithm)
