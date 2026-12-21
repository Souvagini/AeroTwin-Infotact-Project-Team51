
from pathlib import Path

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PINN_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PINN_DIR / "outputs"

# --------------------------------------------------
# REPRODUCIBILITY
# --------------------------------------------------

RANDOM_SEED = 42

# --------------------------------------------------
# DIMENSIONLESS SPACE-TIME DOMAIN
# --------------------------------------------------

SPACE_MIN = (0.0, 0.0, 0.0)
SPACE_MAX = (1.0, 1.0, 1.0)

TIME_MIN = 0.0
TIME_MAX = 1.0

N_COLLOCATION_POINTS = 5000

# --------------------------------------------------
# PROVISIONAL THERMAL PARAMETERS
# Replace these with finalized values from the
# mathematical modelling report.
# --------------------------------------------------

THERMAL_CONDUCTIVITY = 11.0
DENSITY = 8190.0
SPECIFIC_HEAT = 435.0
CHARACTERISTIC_LENGTH = 0.01

T_REFERENCE = 300.0
T_HOT_GAS = 1200.0
T_COOLANT = 480.0
T_ROOT = 300.0

# No internal volumetric heat generation
VOLUMETRIC_HEAT_SOURCE = 0.0

# --------------------------------------------------
# DERIVED THERMAL PROPERTIES
# --------------------------------------------------

THERMAL_DIFFUSIVITY = (
    THERMAL_CONDUCTIVITY / (DENSITY * SPECIFIC_HEAT)
)

CHARACTERISTIC_TIME = (
    CHARACTERISTIC_LENGTH ** 2 / THERMAL_DIFFUSIVITY
)

TEMPERATURE_SCALE = T_HOT_GAS - T_REFERENCE

if TEMPERATURE_SCALE <= 0:
    raise ValueError(
        "T_HOT_GAS must be greater than T_REFERENCE."
    )

# --------------------------------------------------
# DIMENSIONLESS BOUNDARY TEMPERATURES
# --------------------------------------------------

T_C_STAR = (
    (T_COOLANT - T_REFERENCE) / TEMPERATURE_SCALE
)

T_ROOT_STAR = (
    (T_ROOT - T_REFERENCE) / TEMPERATURE_SCALE
)

# --------------------------------------------------
# PROVISIONAL BIOT NUMBERS
# --------------------------------------------------

BI_G = 1.0
BI_C = 0.5

# --------------------------------------------------
# DERIVED CONVECTION COEFFICIENTS
# --------------------------------------------------

HOT_GAS_CONVECTION_COEFFICIENT = (
    BI_G * THERMAL_CONDUCTIVITY / CHARACTERISTIC_LENGTH
)

COOLANT_CONVECTION_COEFFICIENT = (
    BI_C * THERMAL_CONDUCTIVITY / CHARACTERISTIC_LENGTH
)
