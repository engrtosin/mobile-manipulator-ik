import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from mobile_manipulator_ik.kinematics import forward_kinematics
from mobile_manipulator_ik.solver import pose_error, solve_ik


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "ridgeback_iiwa.json"
BASE_BOUNDS = [
    [-0.15, 0.88],
    [-1.49, -0.54],
    [-np.pi, np.pi],
]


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

        result = solve_ik(
            self.model, target, guess, lift_m, base_bounds=BASE_BOUNDS
        )

        self.assertTrue(result.success, result.message)
        self.assertGreater(result.iterations, 0)
        np.testing.assert_array_equal(guess, guess_before)
        achieved = forward_kinematics(self.model, result.configuration, lift_m)
        _, position_error, orientation_error = pose_error(achieved, target)
        self.assertLessEqual(position_error, 0.001)
        self.assertLessEqual(orientation_error, np.deg2rad(0.5))

    def test_base_x_limit_applies_to_every_trial(self):
        lift_m = 0.002
        guess = np.array(
            [0.0, -0.80, 1.50, 0.2, -0.7, 0.3, 1.3, -0.2, 0.6, 0.1]
        )
        target = forward_kinematics(self.model, guess, lift_m)
        target[0, 3] += 10.0

        bounds = [row.copy() for row in BASE_BOUNDS]
        bounds[0] = [-0.01, 0.01]
        evaluated = []

        def checked_fk(model, configuration, lift_position):
            self.assertGreaterEqual(configuration[0], -0.01)
            self.assertLessEqual(configuration[0], 0.01)
            evaluated.append(configuration[0])
            return forward_kinematics(model, configuration, lift_position)

        with patch("mobile_manipulator_ik.solver.forward_kinematics",
                   side_effect=checked_fk):
            result = solve_ik(
                self.model, target, guess, lift_m,
                base_bounds=bounds, max_iterations=5,
            )

        self.assertFalse(result.success)
        self.assertTrue(any(np.isclose(x, 0.01) for x in evaluated))
    
    def test_fixed_base_converges_without_moving_base(self):
        lift_m = 0.002
        reference = np.array(
            [0.36, -0.80, 1.50, 0.2, -0.7, 0.3, 1.3, -0.2, 0.6, 0.1]
        )
        target = forward_kinematics(self.model, reference, lift_m)
        guess = reference.copy()
        guess[3:] += [-0.10, 0.06, -0.08, 0.09, 0.07, -0.05, 0.04]

        result = solve_ik(
            self.model, target, guess, lift_m,
            base_bounds=BASE_BOUNDS, fixed_base=True,
        )

        self.assertTrue(result.success, result.message)
        self.assertGreater(result.iterations, 0)
        np.testing.assert_array_equal(result.configuration[:3], guess[:3])
        achieved = forward_kinematics(self.model, result.configuration, lift_m)
        _, position_error, orientation_error = pose_error(achieved, target)
        self.assertLessEqual(position_error, 0.001)
        self.assertLessEqual(orientation_error, np.deg2rad(0.5))