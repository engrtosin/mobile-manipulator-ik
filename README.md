# Mobile Manipulator IK

Offline inverse kinematics for a mobile manipulator. This assumes the hardware is an integration of Clearpath Ridgeback and a seven-joint KUKA
iiwa, but of course, can be adapted to any hardware. The goal is to solve for the base pose and arm joint angles together
to reach a desired tool center point (TCP) pose.

## Configuration and frames

The configuration order is `[base_x, base_y, base_yaw, q1, ..., q7]`, where the `q` values are iiwa joint angles.
Translations are in metres and angles are in radians. Base X and Y locate
the `base_link` origin in the task world frame. Base yaw rotates about
world +Z, positive counterclockwise when viewed from above.

The mobile manipulator hardware has a gripper as its end effector with reference, `gripper_tcp`.
`target_tcp_world` is a 4 × 4 homogeneous transform. It maps coordinates
expressed in `gripper_tcp` into world coordinates. Its last column gives
the TCP origin in world coordinates. The robot also has a lift
that needs to be considered in forward kinematics,
but its position is a fixed task input, outside the ten optimized variables.

`examples/task_001.json` illustrates the task input format.

## Robot model

`models/ridgeback_iiwa.json` describes the Ridgeback–iiwa kinematic chain
from `base_link` to `gripper_tcp`, including joint axes, limits, and the
lift’s mimic relationship. This was generated from a URDF extractor.

To adapt the project to another mobile manipulator, use its URDF and set
the base link, TCP link, and arm joint order. Configure any auxiliary
joints held fixed during IK, such as the lift. If the base has different
motion constraints, update the base kinematics and Jacobian accordingly.

## Forward kinematics

Forward kinematics computes the world pose of `gripper_tcp` from the
planar base pose, the seven arm joint angles, and the fixed lift position.
The implementation chains homogeneous transforms from the expanded URDF.

## Combined base–arm Jacobian

The analytical \(6 \times 10\) body Jacobian maps rates of the three
planar base variables and seven arm joints to TCP velocity. The first
three rows are angular velocity and the last three are linear velocity
at the TCP origin, both expressed in TCP coordinates.

Base X and Y contribute pure translations. Base yaw and the arm joints
contribute rotation about their respective axes. For each rotational
column, the TCP's linear velocity comes from the cross product of the
axis and the offset from the joint pivot to the TCP. The lift stays fixed
during IK and affects the geometry through FK.

The tests verify all ten analytical columns using central finite
differences of forward kinematics.

## Inverse kinematics

`solve_ik()` takes a desired world-frame TCP pose, one initial
configuration, and a fixed lift position. It uses the combined body
Jacobian and scaled damped least squares to update the base pose and
arm joints together. The pose error is the SE(3) logarithm of the target
relative to the current TCP. Backtracking reduces the step until FK
confirms that the error decreases.

The solver takes one initial guess and enforces task-defined base bounds
and URDF arm joint limits. Each trial step is projected into those limits
before forward kinematics evaluates it.
The solver returns the final configuration, achieved TCP pose,
position and orientation errors, and convergence status. The default
tolerances are 1 mm and 0.5°.

Pass `fixed_base=True` to hold the initial base pose and solve using
only the seven arm joints. The default solves for the base and arm together.

## Run a task

```bash
python solve_task.py examples/task_001.json --output /tmp/sol_task_001.json
```

The runner tries every initial guess in the task JSON and saves one result
per seed. It selects the converged result with the smallest TCP position
error, using orientation error to break ties. If no seed converges, it
still saves the report with `selected_seed_index: null` and exits with
code `2`.

Add `--fixed-base` to hold the base at each seed's starting pose and solve
using only the arm joints. Use the same starting base pose across seeds
to compare results at one parked position.

The report contains IK results only, with no collision checking.

## Tests

```bash
python -m unittest discover -s tests -v
python -m pip install -r requirements.txt
```