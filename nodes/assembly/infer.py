"""Predict relative setpoints from a calibrated observation, without a scene file."""

import argparse
from pathlib import Path

import numpy as np

from .data import prefix
from .policy import predict
from .scenes import TASKS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/assembly/policy.npz"))
    args = parser.parse_args()
    with np.load(args.model) as policy:
        actions = predict(policy, args.task, prefix(args.video))
    np.savetxt(
        args.output,
        actions,
        delimiter=",",
        header="dx_mm,dy_mm,dz_mm,d_slope_x,d_slope_y,clockwise_turns",
    )


if __name__ == "__main__":
    main()
