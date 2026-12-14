"""Unitree G1 constants"""

from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets" / "unitree_g1"
SCENE_XML = ASSETS_DIR / "scene_flat.xml"

# Pelvis IMU sensors, and whole-body angular momentum
LOCAL_LINVEL_SENSOR = "imu_lin_vel"
GYRO_SENSOR = "imu_ang_vel"
ANGMOM_SENSOR = "root_angmom"

# Per-joint action scale (mjlab G1_ACTION_SCALE = 0.25 * effort / kp), in
# actuator order.
_HIP_PITCH_YAW = 0.5475464629911068
_HIP_ROLL_KNEE = 0.35066146637882434
_DEFAULT = 0.43857731392336724
_WRIST = 0.07450087032950714
_ARM = (_DEFAULT,) * 5 + (_WRIST,) * 2  # shoulder x3, elbow, wrist roll, pitch, yaw
_LEG = (
    _HIP_PITCH_YAW,
    _HIP_ROLL_KNEE,
    _HIP_PITCH_YAW,
    _HIP_ROLL_KNEE,
    _DEFAULT,
    _DEFAULT,
)
ACTION_SCALE = _LEG + _LEG + (_HIP_PITCH_YAW, _DEFAULT, _DEFAULT) + _ARM + _ARM

# Feet: bodies (for contact sensing), sites (for height/velocity), and collision
# geoms (whose friction is randomized), in (left, right) order
FOOT_BODY_NAMES = ("left_ankle_roll_link", "right_ankle_roll_link")
FOOT_SITE_NAMES = ("left_foot", "right_foot")
FOOT_GEOM_NAMES = tuple(
    f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 8)
)

# Body used for the upright reward / fall termination, and whose COM is randomized
TORSO_BODY = "torso_link"

# Per-joint posture reward stds (mjlab), for standing / walking / running.
# Order: leg (hip pitch, roll, yaw, knee, ankle pitch, roll) x2, waist (yaw,
# roll, pitch), arm (shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw) x2
POSE_STD_STANDING = (0.05,) * 29
_LEG_WALK = (0.3, 0.15, 0.15, 0.35, 0.25, 0.1)
_ARM_WALK = (0.15, 0.15, 0.1, 0.15, 0.3, 0.3, 0.3)
POSE_STD_WALKING = _LEG_WALK + _LEG_WALK + (0.2, 0.08, 0.1) + _ARM_WALK + _ARM_WALK
_LEG_RUN = (0.5, 0.2, 0.2, 0.6, 0.35, 0.15)
_ARM_RUN = (0.5, 0.2, 0.15, 0.35, 0.3, 0.3, 0.3)
POSE_STD_RUNNING = _LEG_RUN + _LEG_RUN + (0.3, 0.08, 0.2) + _ARM_RUN + _ARM_RUN
