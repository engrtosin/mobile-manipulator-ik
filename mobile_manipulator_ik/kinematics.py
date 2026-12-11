"""Forward kinematics for a planar base and its arm."""

import numpy as np
from scipy.spatial.transform import Rotation

from .configuration import CONFIGURATION_ORDER


def transform(translation, rotation=None):
    result = np.eye(4)
    result[:3, 3] = translation
    if rotation is not None:
        result[:3, :3] = rotation
    return result


def joint_motion(joint, position):
    """Return the motion in the joint's local frame."""
    kind = joint["type"]
    if kind == "fixed":
        return np.eye(4)

    axis = np.asarray(joint["axis"], dtype=float)
    length = np.linalg.norm(axis)
    if not np.isfinite(length) or length == 0:
        raise ValueError("A moving joint needs a finite, nonzero axis")
    axis = axis / length

    if kind in ("revolute", "continuous"):
        rotation = Rotation.from_rotvec(axis * position).as_matrix()
        return transform([0.0, 0.0, 0.0], rotation)
    if kind == "prismatic":
        return transform(axis * position)
    raise ValueError(f"Unsupported joint type: {kind}")


def forward_kinematics(model, configuration, lift_m):
    """Return the transform that maps TCP coordinates into world coordinates."""
    world_tcp, _ = evaluate_chain(model, configuration, lift_m)
    return world_tcp


def evaluate_chain(model, configuration, lift_m):
    """Return the world TCP pose and the pre-motion arm joint poses."""
    q = np.asarray(configuration, dtype=float)
    if q.shape != (len(CONFIGURATION_ORDER),) or not np.isfinite(q).all():
        raise ValueError("Expected 10 finite configuration values")
    if not np.isfinite(lift_m):
        raise ValueError("Lift position must be finite")

    x, y, yaw = q[:3]
    world_link = transform(
        [x, y, 0.0], Rotation.from_euler("z", yaw).as_matrix()
    )

    arm_order = model["arm_joint_order"]
    positions = dict(zip(arm_order, q[3:], strict=True))
    positions[model["lift_driver_joint"]] = lift_m
    arm_joints = set(arm_order)
    arm_frames = {}

    for name in model["tcp_chain"]:
        joint = model["joints"][name]
        origin = joint["origin"]
        origin_rotation = Rotation.from_euler("xyz", origin["rpy"]).as_matrix()
        world_joint = world_link @ transform(origin["xyz"], origin_rotation)

        if name in arm_joints:
            arm_frames[name] = world_joint

        mimic = joint["mimic"]
        if mimic is not None:
            positions[name] = (
                mimic["multiplier"] * positions[mimic["joint"]] + mimic["offset"]
            )

        position = 0.0 if joint["type"] == "fixed" else positions[name]
        world_link = world_joint @ joint_motion(joint, position)

    return world_link, arm_frames