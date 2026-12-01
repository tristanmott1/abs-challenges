from pathlib import Path

import numpy as np

FILE_PATH = Path(__file__).resolve().parents[1].as_posix() + "/"

# Source data
STATCAST_START_DATE = "2026-01-01"
STATCAST_END_DATE = "2026-12-31"

# Vision, prior, and threshold grids
CATCHER_VISIONS = np.linspace(2.4, 1.2, 8)
BATTER_VISIONS = np.linspace(3.6, 1.5, 8)
CATCHER_PRIORS = np.linspace(0.50, 0.51, 2)
BATTER_PRIORS = np.linspace(0.50, 0.51, 2)
THRESHOLDS = np.linspace(0.95, 0.05, 10)

# Strike zone and spatial grid (feet)
BALL_RADIUS = 1.45 / 12
ZONE_HALF_WIDTH = 8.5 / 12
GRID_STEP = 0.01
PRIOR_BANDWIDTH = 0.10
POINTS_PER_CELL = 10
X_LIMIT = 2.5
Z_LIMIT = 3.0

# Average players and game limits
BATTERS = [(2.6, 0.5, 1.0)]
CATCHERS = [(1.6, 0.5, 1.0)]
MAX_INNINGS = 18
MAX_SCORE_MARGIN = 18
ABS_CHALLENGES = 2

# Learning split and random seed
TEST_SIZE = 0.10
MIN_TEST_SAMPLES = 10
SEED = 42
Q_CUTOFF = 0.001

# Vision hierarchy hyperpriors
VISION_HYPERS = {
  "batter": {"mean_loc": 0.0, "mean_sd": 0.25, "sd_scale": 1.3},
  "catcher": {"mean_loc": 0.60, "mean_sd": 0.25, "sd_scale": 0.85}
}

# Aggression prior standard deviations
AGGRESSION_SDS = {
  "batter": {"beta": 0.5, "league": 1.0, "count": 0.5, "bases": 0.4,
             "outs": 0.4, "challenges": 0.25, "player": 0.4, "team": 1.0},
  "catcher": {"beta": 0.5, "league": 1.0, "count": 0.35, "bases": 0.4,
              "outs": 0.4, "challenges": 0.25, "player": 0.4, "team": 1.0}
}

# Sampling and prediction
ROUNDING_SD = 0.25
TUNE = 1000
N_SAMPLES = 1000
N_CHAINS = 1
PREDICTION_DRAWS = 200
TARGET_ACCEPT = 0.9

# Leaderboard minimum opportunities
MIN_BATTER_SAMPLES = 200
MIN_CATCHER_SAMPLES = 1000
