import json
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from mobile_manipulator_ik.jacobian import body_jacobian
from mobile_manipulator_ik.kinematics import forward_kinematics


MODEL_PATH = Path(__file__).resolve().parents[1] / "models/ridgeback_iiwa.json"


class JacobianTests(unittest.TestCase):
    def test_columns_match_central_finite_differences(self):
        model = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
        configurations = [
            np.zeros(10),
            np.array([0.36, -0.80, 1.50, 0.2, -0.7, 0.3, 1.3, -0.2, 0.6, 0.1]),
        ]
        lift_m = 0.05
        step = 1e-6

        for q in configurations:
            reference = forward_kinematics(model, q, lift_m)
            tcp_from_world = reference[:3, :3].T
            analytical = body_jacobian(model, q, lift_m)

            for column in range(len(q)):
                delta = np.zeros_like(q)
                delta[column] = step
                plus = forward_kinematics(model, q + delta, lift_m)
                minus = forward_kinematics(model, q - delta, lift_m)

                rotation_delta = minus[:3, :3].T @ plus[:3, :3]
                angular = Rotation.from_matrix(rotation_delta).as_rotvec() / (2 * step)
                linear = tcp_from_world @ (
                    (plus[:3, 3] - minus[:3, 3]) / (2 * step)
                )

                np.testing.assert_allclose(
                    analytical[:, column],
                    np.r_[angular, linear],
                    atol=1e-7,
                    rtol=1e-6,
                    err_msg=f"Jacobian column {column} at {q}",
                )