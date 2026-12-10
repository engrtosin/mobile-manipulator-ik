import json
from pathlib import Path
import unittest

import numpy as np

from mobile_manipulator_ik.kinematics import forward_kinematics


MODEL_PATH = Path(__file__).resolve().parents[1] / "models/ridgeback_iiwa.json"


class ForwardKinematicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = json.loads(MODEL_PATH.read_text(encoding="utf-8"))

    def test_zero_configuration_matches_reference(self):
        tcp = forward_kinematics(self.model, np.zeros(10), lift_m=0.0)
        np.testing.assert_allclose(tcp[:3, 3], [0.29, 0.0, 2.1786], atol=1e-6)
        np.testing.assert_allclose(tcp[:3, :3], np.eye(3), atol=5e-6)

    def test_base_yaw_rotates_the_arm_mount_offset(self):
        configuration = np.zeros(10)
        configuration[:3] = [0.5, -0.8, np.pi / 2]

        tcp = forward_kinematics(self.model, configuration, lift_m=0.0)

        np.testing.assert_allclose(tcp[:3, 3], [0.5, -0.51, 2.1786], atol=1e-6)

    def test_upper_lift_mimics_lower_lift(self):
        configuration = np.zeros(10)
        low = forward_kinematics(self.model, configuration, lift_m=0.0)
        high = forward_kinematics(self.model, configuration, lift_m=0.05)

        np.testing.assert_allclose(high[:3, 3] - low[:3, 3], [0.0, 0.0, 0.10],
                                   atol=1e-9)