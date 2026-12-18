"""Two calibrated telecentric cameras. All dimensions here are in mm."""

import numpy as np

CENTER = np.array([-420.0, 0.0, -60.0])
# image right and image up in the robot base frame
RIGHT = np.array([0.0, 1.0, 0.0])
UP = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])
FIELD = 352
HEIGHT = 232
# Dimensions common to all tasks, independent of pose and workpiece size.
POSTS = np.array([89.0, 114.0])
INDEX = 101.5
BEAD = 8.0
CLOCK_R = 14.0
CLOCK_SIZE = 2.2
