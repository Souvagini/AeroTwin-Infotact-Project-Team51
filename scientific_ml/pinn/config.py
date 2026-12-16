
from pathlib import Path

PINN_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PINN_DIR / "outputs"

RANDOM_SEED = 42

SPACE_MIN = (0.0, 0.0, 0.0)
SPACE_MAX = (1.0, 1.0, 1.0)

TIME_MIN = 0.0
TIME_MAX = 1.0

N_COLLOCATION_POINTS = 5000

VOLUMETRIC_HEAT_SOURCE = 0.0
