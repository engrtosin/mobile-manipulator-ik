import json
from pathlib import Path
import unittest

import numpy as np

from mobile_manipulator_ik.kinematics import forward_kinematics
from solve_task import solve_task


ROOT = Path(__file__).resolve().parents[1]


class TaskRunnerTests(unittest.TestCase):
    def test_keeps_every_seed_and_selects_best_converged_result(self):
        model = json.loads((ROOT / "models/ridgeback_iiwa.json").read_text())
        task = json.loads((ROOT / "examples/task_001.json").read_text())
        lift_m = task["robot"]["lift_lower_joint_m"]

        reference = np.asarray(task["ik"]["initial_guesses"][0], dtype=float)
        nearby = reference.copy()
        nearby[0] += 0.05
        task["ik"]["initial_guesses"] = [nearby.tolist(), reference.tolist()]
        task["target_tcp_world"] = forward_kinematics(
            model, reference, lift_m
        ).tolist()

        report = solve_task(task, model)

        self.assertEqual(report["seeds_tested"], 2)
        self.assertEqual(report["seeds_converged"], 2)
        self.assertEqual([row["seed_index"] for row in report["solutions"]], [1, 2])
        self.assertEqual(report["selected_seed_index"], 2)
        self.assertEqual(report["solutions"][1]["iterations"], 0)