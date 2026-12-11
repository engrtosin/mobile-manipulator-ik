import json
from pathlib import Path
import unittest

import numpy as np

from mobile_manipulator_ik.kinematics import forward_kinematics
from mobile_manipulator_ik.solver import pose_error, solve_ik


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "ridgeback_iiwa.json"


class SolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = json.loads(MODEL_PATH.read_text(encoding="utf-8"))

    def test_converges_to_reachable_target(self):
        lift_m = 0.002
        reference = np.array(
            [0.36, -0.80, 1.50, 0.2, -0.7, 0.3, 1.3, -0.2, 0.6, 0.1]
        )
        target = forward_kinematics(self.model, reference, lift_m)
        guess = reference + np.array(
            [0.08, -0.05, 0.12, -0.2, 0.1, -0.15, 0.1, 0.1, -0.1, 0.1]
        )
        guess_before = guess.copy()

        result = solve_ik(self.model, target, guess, lift_m)

        self.assertTrue(result.success, result.message)
        self.assertGreater(result.iterations, 0)
        np.testing.assert_array_equal(guess, guess_before)
        achieved = forward_kinematics(self.model, result.configuration, lift_m)
        _, position_error, orientation_error = pose_error(achieved, target)
        self.assertLessEqual(position_error, 0.001)
        self.assertLessEqual(orientation_error, np.deg2rad(0.5))