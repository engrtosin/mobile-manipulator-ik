"""Names and ordering for the whole-body IK configuration. Base, then arm"""

BASE_VARIABLES = ("base_x", "base_y", "base_yaw")
ARM_JOINTS = ("joint_a1", "joint_a2", "joint_a3", "joint_a4",
              "joint_a5", "joint_a6", "joint_a7")
CONFIGURATION_ORDER = BASE_VARIABLES + ARM_JOINTS