"""Run the offline IK solver for every initial guess in a task JSON."""

import argparse
import json
from pathlib import Path

from mobile_manipulator_ik.solver import solve_ik


DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "ridgeback_iiwa.json"


def solve_task(task, model, *, fixed_base=False):
    """Return all IK attempts and select the converged seed with the best pose error."""
    target = task["target_tcp_world"]
    lift_m = task["robot"]["lift_lower_joint_m"]
    settings = task["ik"]
    seeds = settings["initial_guesses"]
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("The task must provide at least one initial guess")

    solutions = []
    for index, seed in enumerate(seeds, start=1):
        result = solve_ik(
            model,
            target,
            seed,
            lift_m,
            base_bounds=settings["base_bounds_world_xy_yaw"],
            fixed_base=fixed_base,
        )
        solutions.append({
            "seed_index": index,
            "success": result.success,
            "base_pose_world_xy_yaw": result.configuration[:3].tolist(),
            "arm_joints_rad": result.configuration[3:].tolist(),
            "achieved_tcp_world": result.achieved_tcp_world.tolist(),
            "position_error_m": result.position_error_m,
            "orientation_error_rad": result.orientation_error_rad,
            "iterations": result.iterations,
            "message": result.message,
        })

    converged = [row for row in solutions if row["success"]]
    best = min(
        converged,
        key=lambda row: (row["position_error_m"], row["orientation_error_rad"]),
        default=None,
    )

    return {
        "task_id": task["task_id"],
        "target_tcp_world": target,
        "fixed_base": fixed_base,
        "success": best is not None,
        "selected_seed_index": best["seed_index"] if best is not None else None,
        "seeds_tested": len(solutions),
        "seeds_converged": len(converged),
        "solutions": solutions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    parser.add_argument("--robot-model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixed-base", action="store_true")
    args = parser.parse_args()

    if args.output.resolve() in (args.task.resolve(), args.robot_model.resolve()):
        parser.error("The output path must be separate from the task and robot model")

    try:
        task = json.loads(args.task.read_text(encoding="utf-8"))
        model = json.loads(args.robot_model.read_text(encoding="utf-8"))
        report = solve_task(task, model, fixed_base=args.fixed_base)
        contents = json.dumps(report, indent=2, allow_nan=False) + "\n"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(contents, encoding="utf-8")
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"{error}\n")

    print(f"{report['seeds_converged']}/{report['seeds_tested']} seeds converged")
    print(f"Saved {args.output}")
    return 0 if report["success"] else 2


if __name__ == "__main__":
    raise SystemExit(main())