"""Combined planar base and arm Jacobian at the gripper TCP."""

import numpy as np

from .configuration import CONFIGURATION_ORDER
from .kinematics import evaluate_chain


def body_jacobian(model, configuration, lift_m):
    """Return angular then linear TCP velocity per unit configuration rate."""
    world_tcp, arm_frames = evaluate_chain(model, configuration, lift_m)
    tcp_position = world_tcp[:3, 3]
    base_position = np.array([configuration[0], configuration[1], 0.0])

    jacobian = np.zeros((6, len(CONFIGURATION_ORDER)))
    jacobian[3:, 0] = [1.0, 0.0, 0.0]
    jacobian[3:, 1] = [0.0, 1.0, 0.0]

    yaw_axis = np.array([0.0, 0.0, 1.0])
    jacobian[:3, 2] = yaw_axis
    jacobian[3:, 2] = np.cross(yaw_axis, tcp_position - base_position)

    for column, name in enumerate(model["arm_joint_order"], start=3):
        joint_pose = arm_frames[name]
        local_axis = np.asarray(model["joints"][name]["axis"], dtype=float)
        unit_axis = local_axis / np.linalg.norm(local_axis)
        world_axis = joint_pose[:3, :3] @ unit_axis
        jacobian[:3, column] = world_axis
        jacobian[3:, column] = np.cross(
            world_axis, tcp_position - joint_pose[:3, 3]
        )

    tcp_from_world = world_tcp[:3, :3].T
    jacobian[:3] = tcp_from_world @ jacobian[:3]
    jacobian[3:] = tcp_from_world @ jacobian[3:]
    return jacobian