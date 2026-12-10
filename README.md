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

## Tests

```bash
python -m unittest discover -s tests -v
python -m pip install -r requirements.txt
```