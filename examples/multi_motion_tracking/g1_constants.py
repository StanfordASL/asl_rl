"""Unitree G1 constants"""

from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets" / "unitree_g1"
SCENE_XML = ASSETS_DIR / "scene_flat.xml"

# Pelvis IMU sensors.
GYRO_SENSOR = "imu_ang_vel"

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

# Foot collision geoms whose friction is randomized.
FOOT_GEOM_NAMES = tuple(
    f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 8)
)

# Leg collision capsules (left, right), for the leg clearance cost
LEG_GEOM_NAMES = tuple(
    tuple(
        f"{side}_{part}_collision" for part in ("hip", "thigh", "shin", "linkage_brace")
    )
    + tuple(f"{side}_foot{i}_collision" for i in range(1, 8))
    for side in ("left", "right")
)

# Body the reference motion is anchored to, and the body whose COM is randomized.
# Unlike BeyondMimic (the torso), we anchor to the pelvis, as SuperMimic and XMimic do:
# it's the root of the world model's state (and where the IMU is), so the anchor terms
# don't depend on the waist joints
ANCHOR_BODY = "pelvis"
COM_RANDOMIZATION_BODY = "torso_link"

# Bodies tracked by the motion command, in mjlab order.
TRACKED_BODY_NAMES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)

# End effectors checked by the body-position termination.
EE_BODY_NAMES = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
)

# Indices into TRACKED_BODY_NAMES (and the motion's body axis)
ANCHOR_IDX = TRACKED_BODY_NAMES.index(ANCHOR_BODY)
EE_IDX = tuple(TRACKED_BODY_NAMES.index(n) for n in EE_BODY_NAMES)
