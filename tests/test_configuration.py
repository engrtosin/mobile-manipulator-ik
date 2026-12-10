import unittest

from mobile_manipulator_ik.configuration import CONFIGURATION_ORDER


class ConfigurationTests(unittest.TestCase):
    def test_configuration_order(self):
        self.assertEqual(
            CONFIGURATION_ORDER,
            ("base_x", "base_y", "base_yaw",
             "joint_a1", "joint_a2", "joint_a3", "joint_a4",
             "joint_a5", "joint_a6", "joint_a7"),
        )
