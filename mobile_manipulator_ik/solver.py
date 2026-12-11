"""Bounded, single-seed whole-body inverse kinematics."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .jacobian import body_jacobian
from .kinematics import forward_kinematics


@dataclass
class IKResult:
    success: bool
    configuration: np.ndarray
    achieved_tcp_world: np.ndarray
    position_error_m: float
    orientation_error_rad: float
    iterations: int
    message: str


def pose_error(current, target):
    """Return the SE(3) log error in the current TCP frame and physical errors."""
    world_from_tcp = current[:3, :3]
    position_delta_world = target[:3, 3] - current[:3, 3]
    relative_position = world_from_tcp.T @ position_delta_world
    relative_rotation = world_from_tcp.T @ target[:3, :3]

    angular = Rotation.from_matrix(relative_rotation).as_rotvec()
    angle = np.linalg.norm(angular)
    x, y, z = angular
    skew = np.array([
        [0.0, -z, y],
        [z, 0.0, -x],
        [-y, x, 0.0],
    ])

    # Use the series near zero to avoid subtracting nearly equal numbers.
    if angle < 1e-5:
        coefficient = 1.0 / 12.0 + angle**2 / 720.0
    else:
        coefficient = (
            1.0 - 0.5 * angle / np.tan(0.5 * angle)
        ) / angle**2

    inverse_left_jacobian = np.eye(3) - 0.5 * skew + coefficient * (skew @ skew)
    linear = inverse_left_jacobian @ relative_position
    return np.r_[angular, linear], float(np.linalg.norm(position_delta_world)), float(angle)


def configuration_bounds(model, base_bounds):
    """Return lower and upper limits in base-then-arm order."""
    base = np.asarray(base_bounds, dtype=float)
    if base.shape != (3, 2):
        raise ValueError("Expected lower and upper bounds for base X, Y, and yaw")

    arm = []
    for name in model["arm_joint_order"]:
        limits = model["joints"][name].get("limits")
        if not limits or "lower" not in limits or "upper" not in limits:
            raise ValueError(f"Missing position limits for arm joint {name}")
        arm.append([limits["lower"], limits["upper"]])

    arm = np.asarray(arm, dtype=float)
    if arm.shape != (7, 2):
        raise ValueError("Expected position limits for seven arm joints")

    bounds = np.vstack((base, arm))
    if not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("Each bound must have finite lower < upper")

    return bounds[:, 0], bounds[:, 1]


def solve_ik(model, target, initial_guess, lift_m, *, base_bounds,
             fixed_base=False, max_iterations=160, damping=0.08,
             position_tolerance_m=0.001,
             orientation_tolerance_rad=np.deg2rad(0.5)):
    """Find a bounded configuration that reaches the desired world TCP pose."""
    target = np.asarray(target, dtype=float)
    if target.shape != (4, 4) or not np.isfinite(target).all():
        raise ValueError("Target must be a finite 4 x 4 transform")
    rotation = target[:3, :3]
    if (not np.allclose(target[3], [0, 0, 0, 1])
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-8)):
        raise ValueError("Target must be a proper rigid transform")

    settings = [damping, position_tolerance_m, orientation_tolerance_rad]
    if max_iterations < 0 or not np.isfinite(settings).all() or min(settings) <= 0:
        raise ValueError("Invalid IK iteration, damping, or tolerance settings")

    q = np.array(initial_guess, dtype=float, copy=True)
    lower, upper = configuration_bounds(model, base_bounds)
    if q.shape != lower.shape or not np.isfinite(q).all():
        raise ValueError("Expected 10 finite configuration values")
    if np.any((q < lower) | (q > upper)):
        raise ValueError("Initial guess is outside the configuration bounds")

    configuration_scale = np.array(
        [0.10, 0.10, np.deg2rad(15)] + [np.deg2rad(30)] * 7
    )
    active = slice(3, None) if fixed_base else slice(None)
    active_scale = configuration_scale[active]
    task_scale = np.array([np.deg2rad(15)] * 3 + [0.10] * 3)
    damping_matrix = damping**2 * np.eye(6)

    for iteration in range(max_iterations + 1):
        tcp = forward_kinematics(model, q, lift_m)
        error, position_error, orientation_error = pose_error(tcp, target)
        if (position_error <= position_tolerance_m
                and orientation_error <= orientation_tolerance_rad):
            return IKResult(True, q, tcp, position_error, orientation_error,
                            iteration, "Converged")
        if iteration == max_iterations:
            break

        jacobian = body_jacobian(model, q, lift_m)[:, active]
        scaled_jacobian = jacobian * active_scale / task_scale[:, None]
        scaled_error = error / task_scale
        step = scaled_jacobian.T @ np.linalg.solve(
            scaled_jacobian @ scaled_jacobian.T + damping_matrix,
            scaled_error,
        )
        step /= max(1.0, np.max(np.abs(step)))
        step *= active_scale

        current_cost = np.linalg.norm(scaled_error)
        for backtrack in range(20):
            # Evaluate the projected pose that the solver can actually accept.
            trial = q.copy()
            trial[active] = np.clip(
                q[active] + 0.5**backtrack * step,
                lower[active],
                upper[active],
            )
            trial_tcp = forward_kinematics(model, trial, lift_m)
            trial_error, _, _ = pose_error(trial_tcp, target)
            if np.linalg.norm(trial_error / task_scale) < current_cost - 1e-10:
                q = trial
                break
        else:
            return IKResult(False, q, tcp, position_error, orientation_error,
                            iteration, "No reducing step found")

    return IKResult(False, q, tcp, position_error, orientation_error,
                    iteration, "Iteration limit reached")