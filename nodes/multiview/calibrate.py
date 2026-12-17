"""Inspect or calibrate a pair of ZED 2i cameras using a 5x5 ChArUco board or a 36h11 tag."""
import argparse
import csv
from contextlib import nullcontext
from tempfile import NamedTemporaryFile
from collections import deque
from pathlib import Path
import signal
import sys
import time

import cv2
import numpy as np

from . import charuco, samples
from .geometry import (HOLDOUT, MIN_TRAIN, check_cameras, coverage, load, matrix,
                       save, solve, view_geometry)
from .stream import DEFAULT, paired, settings


def detector():
    options = cv2.aruco.DetectorParameters()
    options.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), options)


def locate(reader, bgr):
    corners, ids, _ = reader.detectMarkers(bgr)
    if ids is None or np.count_nonzero(ids == 0) != 1:
        return None
    p = corners[np.flatnonzero(ids.ravel() == 0)[0]].reshape(4, 2)
    if (np.min(np.linalg.norm(p-np.roll(p, 1, axis=0), axis=1)) < 24 or
            np.any(p < 6) or np.any(p > np.array(bgr.shape[1::-1])-6)):
        return None
    return p


class StablePair:
    def __init__(self):
        self.recent = deque(maxlen=6)

    def update(self, corners, stamp):
        if any(p is None for p in corners):
            self.recent.clear()
            return None
        if self.recent and not 0 < stamp-self.recent[-1][0] <= 120000:
            self.recent.clear()
        self.recent.append((stamp, np.array(corners)))
        if len(self.recent) < self.recent.maxlen:
            return None
        points = np.array([p for _, p in self.recent])
        if points.shape[2] == len(charuco.GRID):
            # Require the same IDs in both views for at least 4 of the 6 frames.
            present = np.isfinite(points).all(axis=(1, 3))
            mask = (present.sum(axis=0) >= 4) & present[-1]
            if not charuco.enough(mask):
                return None
            points[:, :, ~mask] = np.nan
            points = np.where(present[:, None, :, None], points, np.nan)
            middle = np.full_like(points[0], np.nan)
            middle[:, mask] = np.nanmedian(points[:, :, mask], axis=0)
            # An unstable corner in either camera disqualifies that ID in both
            # views. Never discard just one camera or invent missing positions.
            residual = np.linalg.norm(points[:, :, mask]-middle[:, mask], axis=-1)
            mask[mask] = np.nanmax(residual, axis=(0, 1)) <= 2.5
            if not charuco.enough(mask):
                return None
            middle[:, ~mask] = np.nan
            return middle
        middle = np.median(points, axis=0)
        return middle if np.max(np.linalg.norm(points-middle, axis=-1)) <= 2. else None


def movement(a, b):
    if a.shape[1] == len(charuco.GRID):
        # A change in the visible subset alone must not count as board motion.
        delta = charuco.footprint(a)-charuco.footprint(b)
        return np.max(np.linalg.norm(delta[:, 2], axis=1))
    return np.max(np.linalg.norm(a-b, axis=-1))


def duplicate(sample, pairs):
    return any(movement(sample, old) < 14 for old in pairs)


class AutoCapture:
    """Keep a fixed anchor through brief gaps. Slow drift must not accumulate."""

    def __init__(self, is_charuco):
        self.is_charuco = is_charuco
        self.duration = 300000 if is_charuco else 600000
        self.reset()

    def reset(self):
        self.anchor = None
        self.start = self.last = self.count = 0
        self.progress = 0.

    def aligned(self, sample):
        if not self.is_charuco:
            return movement(self.anchor, sample) <= 2.
        # Compare the same measured IDs, not centres estimated from two
        # different subsets. Check rotation as well as translation.
        ids = charuco.common(self.anchor) & charuco.common(sample)
        if ids.sum() < 4:
            return False
        errors = np.linalg.norm((sample-self.anchor)[:, ids], axis=-1)
        return np.max(np.percentile(errors, 80, axis=1)) <= 3.

    def update(self, sample, stamp):
        if self.anchor is not None and not 0 < stamp-self.last <= 120000:
            self.reset()
        if sample is None:
            return False
        if self.anchor is None or not self.aligned(sample):
            self.anchor, self.start, self.count = sample, stamp, 0
        self.last = stamp
        self.count += 1
        self.progress = min(1., (stamp-self.start)/self.duration, self.count/5)
        return self.progress >= 1.


def select_target(args, saved=None, *, board_mm=75.):
    if saved is not None and args.tag_mm is None and args.board_mm is None:
        if saved.get("target") == charuco.NAME:
            return True, saved["board_m"]
        return False, saved["tag_m"]
    if args.tag_mm is not None:
        return False, args.tag_mm/1000
    return True, (board_mm if args.board_mm is None else args.board_mm)/1000


def window_closed(window):
    try:
        return cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error as exc:
        # Qt can destroy guiReceiver during waitKey when X is clicked.
        if "NULL guiReceiver" in str(exc):
            return True
        raise


def guide(pairs, size, is_charuco, verify):
    if verify:
        return "New positions in the hand workspace" if len(pairs) < HOLDOUT else "ENTER to verify"
    if not pairs:
        return "Start in the overlap. Face the board towards both cameras."
    # Check how many more independent positions are needed before the
    # newest extremes move from the holdout into the training set.
    centers, scales = view_geometry(pairs, is_charuco)
    for remaining in range(HOLDOUT+1):
        end = len(pairs)-HOLDOUT+remaining
        if end >= MIN_TRAIN and coverage(centers[:end], scales[:end], size).min() >= 1.:
            return f"New validation positions needed: {remaining}" if remaining else "ENTER to solve"
    score = coverage(centers, scales, size)
    axis = np.argmin(score.min(axis=0))
    if score.min() < 1.:
        camera = "AB"[np.argmin(score[:, axis])]
        action = ("Move left / right", "Move up / down", "Vary distance")[axis]
        msg = f"{action} (camera {camera})"
    else:
        msg = "Vary position and tilt"
    pct = np.minimum(100, score.min(axis=0)*100).astype(int)
    return f"{msg}    X {pct[0]}%   Y {pct[1]}%   scale {pct[2]}%"


def frame_log(mode):
    if mode == "check":
        return nullcontext(None)
    folder = DEFAULT.parents[1]/"recordings"
    folder.mkdir(exist_ok=True)
    f = NamedTemporaryFile("w", prefix=time.strftime("%Y%m%d-%H%M%S-")+mode+"-",
                           suffix=".csv", dir=folder, delete=False, buffering=1)
    print("采集日志", f.name, flush=True)
    return f


def solve_and_save(cfg, pairs, ka, kb, size, length, is_charuco):
    solution, metrics = solve(pairs, ka, kb, size, length, is_charuco=is_charuco)
    save(cfg, solution, size, length, metrics, ka, kb, is_charuco=is_charuco)
    print("外参已保存", cfg["extrinsics"], metrics, flush=True)


def run(args):
    cfg = settings(args.config)
    is_charuco, length = select_target(args, board_mm=cfg.get("board_mm", 75.))
    resume = getattr(args, "resume", None)
    restored = []
    if resume is not None:
        data, restored, old_size, board_type, old_length = samples.read(resume, cfg)
        if ((args.board_mm is not None or args.tag_mm is not None)
                and (board_type != is_charuco or not np.isclose(old_length, length))):
            raise ValueError("显式指定的板型或尺寸与角点文件不符")
        is_charuco, length = board_type, old_length
        print(f"已读取 {len(restored)} 组，板宽 {length*1000:g} mm", flush=True)
        print(guide(restored, old_size, is_charuco, False), flush=True)
        if args.mode == "solve":
            solve_and_save(cfg, restored, data["front_K"], data["side_K"], old_size, length, is_charuco)
            return
    if not .03 <= length <= .8:
        raise ValueError("请用毫米输入整块棋盘的实测边长或 AprilTag 黑框边长")
    if args.mode == "verify" and not cfg["extrinsics"].exists():
        raise ValueError("尚无外参，请先运行 ./scripts/dual_zed.sh calibrate")
    print(f"A front {cfg['front_serial']}   B side {cfg['side_serial']}   {cfg['resolution']} {cfg['fps']} fps",
          flush=True)
    check = args.mode == "check"
    reader = charuco.detector() if is_charuco else detector()
    if args.mode != "verify":
        print("ChArUco 5x5" if is_charuco else "AprilTag 36h11 ID 0",
              f"width {length*1000:g} mm", flush=True)
    usable = 0
    peak = 0
    stable = StablePair()
    pairs, gaps, stamps = [], [], []
    window = "GoRobot | Dual ZED - "+args.mode
    found = [0, 0]
    hint = ""
    rig = None
    automatic = args.auto
    hold = AutoCapture(is_charuco)
    last_side = None
    skipped = [0, 0]
    last_count = -1
    presets = {ord("0"): length, ord("1"): .075, ord("2"): .180, ord("3"): .270}
    with paired(cfg) as stream, frame_log(args.mode) as logfile:
        snapshot = Path(logfile.name).with_suffix(".npz") if args.mode == "calibrate" else None

        def checkpoint():
            if snapshot is not None:
                first = not snapshot.exists()
                samples.write(snapshot, cfg, pairs, size, ka, kb, length, is_charuco)
                if first:
                    print("角点自动保存到", snapshot, flush=True)

        if logfile:
            log = csv.writer(logfile)
            log.writerow("sensor_ns,skew_ms,points_A,points_B,common,usable,stable,hold_pct,positions,skipped_A,skipped_B,status".split(","))
        for n, (a, b) in enumerate(stream, 1):
            if stream.errors[1]:
                raise RuntimeError(f"侧相机断开: {stream.errors[1]}")
            if n == 1:
                start = time.monotonic()
            stamps.append(a.sensor_ns)
            size = a.bgr.shape[1::-1]
            if b is not None:
                if size != b.bgr.shape[1::-1]:
                    raise ValueError("两台相机分辨率不同")
                gap = abs(a.sensor_ns-b.sensor_ns)/1e6
                gaps.append(gap)
                ka, kb = matrix(a.intrinsics), matrix(b.intrinsics)
                if resume is not None:
                    check_cameras(data, cfg, size, ka, kb)
                    pairs.extend(restored)
                    resume = None
                    checkpoint()
                if args.mode == "verify" and rig is None:
                    rig, data = load(cfg, size, ka, kb)
                    is_charuco, length = select_target(args, data)
                    reader = charuco.detector() if is_charuco else detector()
                    hold = AutoCapture(is_charuco)
            skipped[0] = a.guard_skipped
            if b is not None:
                skipped[1] = b.guard_skipped
            detect = charuco.locate if is_charuco else locate
            corners = [detect(reader, f.bgr) if f is not None else None for f in (a, b)]
            valid = all(p is not None for p in corners)
            seen = [int(np.isfinite(p[:, 0]).sum()) if p is not None else 0 for p in corners]
            count = 4 if valid else 0
            if valid and is_charuco:
                mask = charuco.common(corners)
                count = int(mask.sum())
                peak = max(peak, count)
                valid = charuco.enough(mask)
            usable += int(valid)
            for i, p in enumerate(corners):
                found[i] += int(p is not None)
            if check:
                if n < args.frames and time.monotonic()-start < max(10, args.frames/10):
                    continue
                if not gaps:
                    raise RuntimeError("无同步帧对，检查 USB 和时间戳")
                rate = (n-1)*1e9/(stamps[-1]-stamps[0])
                median, p95 = np.percentile(gaps, [50, 95])
                print(f"front {rate:.2f} fps  paired {len(gaps)}/{n}  skew median {median:.2f} ms "
                      f"p95 {p95:.2f} ms  detected A/B {found}  usable {usable}  guard A/B {skipped}")
                if is_charuco:
                    print(f"ChArUco peak common corners {peak}/16")
                if len(gaps)/n < .8:
                    raise RuntimeError("同步帧不足 80%，检查 USB 或计算负载")
                return
            stamp = a.sensor_ns//1000
            sample = stable.update(corners, stamp) if valid else None
            repeated = sample is not None and duplicate(sample, pairs)
            if repeated or not automatic:
                hold.reset()
            captured = automatic and not repeated and hold.update(sample, stamp)
            if captured:
                pairs.append(sample)
                checkpoint()
                hint = ""
                print(f"已采集 {len(pairs)} 组，时间差 {gap:.1f} ms", flush=True)
            if b is None:
                status = "WAITING FOR B"
            elif not valid:
                status = "MOVE CLOSER / FACE BOTH" if is_charuco else "SHOW ID 0 IN BOTH VIEWS"
            elif repeated:
                status = "MOVE TO NEW POSITION"
            elif captured:
                status = "CAPTURED - MOVE NOW"
            elif sample is None:
                status = "HOLD STILL"
            else:
                status = "AUTO HOLD" if automatic else "READY - SPACE"
            if logfile:
                log.writerow([a.sensor_ns, round(gap, 3) if b is not None else "", *seen, count,
                              int(valid), int(sample is not None), round(hold.progress*100),
                              len(pairs), *skipped, status])
            if last_count != len(pairs):
                guidance = guide(pairs, size, is_charuco, args.mode == "verify")
                last_count = len(pairs)
            tiles = []
            for i, (f, p) in enumerate(zip((a, b), corners)):
                if f is None:
                    # Display only. A cached thumbnail is never used for pairing.
                    tile = np.zeros_like(tiles[0])
                    if last_side is not None and stamp-last_side[0] <= 150000:
                        tile = last_side[1].copy()
                    cv2.rectangle(tile, (0, 0), (640, 34), (30, 30, 30), -1)
                    cv2.putText(tile, "B  PAUSED - NO PAIR", (10, 24), 0, .65, (60, 170, 255), 2)
                    tiles.append(tile)
                    continue
                image = f.bgr.copy()
                if is_charuco:
                    if p is not None:
                        for j in np.flatnonzero(np.isfinite(p).all(axis=1)):
                            color = (0, 255, 100) if valid and mask[j] else (30, 160, 255)
                            cv2.circle(image, tuple(np.rint(p[j]).astype(int)), 4, color, -1)
                elif p is not None:
                    cv2.polylines(image, [p.astype(np.int32)], True, (0, 255, 100), 3)
                    cv2.circle(image, tuple(p[0].astype(int)), 5, (30, 160, 255), -1)
                tile = cv2.resize(image, (640, 360))
                label = f"A FRONT {cfg['front_serial']}" if i == 0 else f"B SIDE {cfg['side_serial']}"
                if is_charuco:
                    label += f"    ChArUco {seen[i]}/16"
                cv2.rectangle(tile, (0, 0), (445, 32), (28, 28, 28), -1)
                cv2.putText(tile, label, (10, 24), 0, .65, (240, 240, 240), 2)
                if i == 1:
                    last_side = stamp, tile
                tiles.append(tile)
            out = cv2.copyMakeBorder(np.hstack(tiles), 0, 122, 0, 0, cv2.BORDER_CONSTANT)
            target = HOLDOUT if rig else MIN_TRAIN+HOLDOUT
            skew = f"{gap:.1f} ms" if b is not None else "--"
            common = f"    common {count}/16" if is_charuco else ""
            cv2.putText(out, f"{status}    {len(pairs)}/{target} min    {length*1000:g} mm    dt {skew}{common}",
                        (14, 392), 0, .76, (50, 230, 170), 2)
            fraction = hold.progress if automatic else float(sample is not None)
            cv2.rectangle(out, (16, 411), (214, 425), (65, 65, 65), -1)
            cv2.rectangle(out, (16, 411), (16+int(198*fraction), 425), (65, 195, 250), -1)
            cv2.putText(out, guidance, (233, 426), 0, .65, (235, 220, 170), 1, cv2.LINE_AA)
            cv2.putText(out, f"Skipped A/B {skipped[0]}/{skipped[1]}", (1040, 426), 0, .57, (200, 200, 200), 1)
            if captured:
                hold.reset()
            controls = "SPACE capture    A auto    U undo    R reset    ENTER finish    Q quit"
            if is_charuco and args.mode == "calibrate":
                controls += f"    Grid mm: 0 = {presets[ord('0')]*1000:g}    1 = 75    2 = 180    3 = 270"
            cv2.putText(out, hint or controls, (14, 464), 0, .57, (230, 230, 230), 1)
            cv2.imshow(window, out)
            key = cv2.waitKey(1) & 255
            if key in (27, ord('q')) or window_closed(window):
                print(f"退出采集，已选 {len(pairs)} 组，共同角点峰值 {peak}，可用帧 {usable}，跳过 A/B {skipped}")
                return
            if is_charuco and args.mode == "calibrate" and key in presets and resume is None:
                if pairs:
                    hint = "Press R to reset before changing board width."
                else:
                    length = presets[key]
                    hold.reset()
                    hint = ""
                    print(f"ChArUco width {length*1000:g} mm", flush=True)
            if key == ord("a"):
                automatic = not automatic
                hold.reset()
                hint = "Auto capture ON" if automatic else "Auto capture OFF"
            if key == ord('r'):
                if pairs:
                    pairs.clear()
                    checkpoint()
                hold.reset()
                stable.recent.clear()
                hint = ""
            if key == ord('u') and pairs:
                pairs.pop()
                checkpoint()
                hold.reset()
                hint = ""
            if key == 32 and sample is not None and not duplicate(sample, pairs):
                pairs.append(sample)
                checkpoint()
                hold.reset()
                hint = "Manual capture. Move to new position."
                print(f"手动采集 {len(pairs)} 组，时间差 {gap:.1f} ms", flush=True)
            if key in (10, 13):
                if len(pairs) < target:
                    hint = f"Need at least {target} positions."
                    continue
                try:
                    if rig is not None:
                        result = rig.validate(ka, kb, pairs, length, is_charuco=is_charuco)
                        print(result, flush=True)
                        if result["edge_p95_mm"] > 10 or result["reproj_p95_px"] > 1.5:
                            raise ValueError("复核超限，请检查支架和外参")
                        print("复核通过")
                    else:
                        solve_and_save(cfg, pairs, ka, kb, size, length, is_charuco)
                    return
                except (ValueError, cv2.error) as exc:
                    print(exc, file=sys.stderr, flush=True)
                    hint = ("See coverage guidance and terminal. Add samples, then press ENTER."
                            if "采样范围" in str(exc) else "FAILED. See terminal. Add more views or press R to restart.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "calibrate", "verify", "solve"))
    parser.add_argument("--resume", type=Path, help="calibrate or solve from a saved .npz (unchanged camera rig)")
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--frames", type=int, default=180)
    targets = parser.add_mutually_exclusive_group()
    targets.add_argument("--board-mm", type=float, help="ChArUco width across 5 squares in mm (overrides board_mm in config)")
    targets.add_argument("--tag-mm", type=float, help="use AprilTag 36h11 ID 0 with this black edge length in mm")
    parser.add_argument("--auto", action="store_true", help="collect stationary views automatically, ENTER to solve")
    args = parser.parse_args()
    if args.mode == "solve" and args.resume is None:
        parser.error("solve requires --resume <samples.npz>")
    if args.resume is not None and args.mode not in ("calibrate", "solve"):
        parser.error("--resume requires calibrate or solve")
    if args.frames < 2:
        parser.error("--frames must be at least 2")
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        run(args)
    except KeyboardInterrupt:
        pass
    except (ValueError, KeyError, RuntimeError, OSError, cv2.error) as exc:
        parser.exit(1, f"dual_zed: {exc}\n")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
