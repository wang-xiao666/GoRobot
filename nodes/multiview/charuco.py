"""calib.io 5 x 5 board. Full printed grid width is the metric reference."""
import cv2
import numpy as np

NAME = "charuco_5x5_4x4"
# The original PDF has twelve markers with IDs 0..11, 15 mm squares, 11 mm markers.
BOARD = cv2.aruco.CharucoBoard(
    (5, 5), 15., 11., cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
GRID = BOARD.getChessboardCorners().reshape(-1, 3) / 75.
MIN_COMMON = 6


def detector():
    return cv2.aruco.CharucoDetector(BOARD)


def locate(reader, image):
    # Small 4x4 symbols lose contrast at HD720. Sharpen the luminance only.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    sharp = cv2.addWeighted(gray, 2., cv2.GaussianBlur(gray, (5, 5), 1.), -1., 0.)
    points, ids, markers, codes = reader.detectBoard(sharp)
    # Retry a small, partially decoded board locally. Keep the two-marker
    # requirement and map pixel centres back to the rectified sensor image.
    if codes is not None and (ids is None or len(ids) < 10):
        seeds = np.asarray(markers).reshape(-1, 4, 2)[codes.ravel() < 12]
        if len(seeds):
            centre = np.rint(np.median(seeds.reshape(-1, 2), axis=0)).astype(int)
            x, y = np.maximum(centre-160, 0)
            patch = sharp[y:centre[1]+160, x:centre[0]+160]
            zoom = cv2.resize(patch, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            refined, indices, _, _ = reader.detectBoard(zoom)
            if indices is not None and (ids is None or len(indices) > len(ids)):
                ids = indices
                points = (refined.reshape(-1, 2)+.5)/2-.5 + np.float32([x, y])
    if ids is None:
        return None
    # Dense indexing keeps the same corner ID across cameras and time. Never
    # supply interpolated or missing corners to stereoCalibrate.
    result = np.full((len(GRID), 2), np.nan, dtype=np.float32)
    result[ids.ravel()] = points.reshape(-1, 2)
    return result


def common(pair):
    return np.isfinite(pair).all(axis=(0, 2))


def enough(mask):
    # Require support over at least three rows and three columns.
    return mask.sum() >= MIN_COMMON and np.all(np.ptp(GRID[mask, :2], axis=0) >= .39)


def footprint(pair):
    """Approximate image centre and scale independently of which IDs are visible."""
    mask = common(pair)
    if not enough(mask):
        raise ValueError("ChArUco 共同角点不足或过于集中")
    xy = GRID[mask, :2] - .5
    design = np.column_stack((xy, np.ones(len(xy))))
    # Used only for diversity/duplicate checks, never as measurements.
    return np.linalg.pinv(design) @ pair[:, mask]
