"""Extract a numerical kinematic model from an expanded URDF."""

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from .configuration import ARM_JOINTS


def read_joint(element):
    """Read one URDF joint, preserving its origin, motion, and mimic data."""
    kind = element.attrib["type"]
    origin = element.find("origin")
    axis = element.find("axis")
    limit = element.find("limit")
    mimic = element.find("mimic")

    origin_attributes = origin.attrib if origin is not None else {}
    return {
        "type": kind,
        "parent": element.find("parent").attrib["link"],
        "child": element.find("child").attrib["link"],
        "origin": {
            "xyz": [float(v) for v in origin_attributes.get("xyz", "0 0 0").split()],
            "rpy": [float(v) for v in origin_attributes.get("rpy", "0 0 0").split()],
        },
        "axis": (
            None if kind == "fixed"
            else [float(v) for v in (axis.attrib["xyz"] if axis is not None else "1 0 0").split()]
        ),
        "limits": (
            {name: float(value) for name, value in limit.attrib.items()}
            if limit is not None else None
        ),
        "mimic": (
            {
                "joint": mimic.attrib["joint"],
                "multiplier": float(mimic.get("multiplier", "1")),
                "offset": float(mimic.get("offset", "0")),
            }
            if mimic is not None else None
        ),
    }


def find_chain(joints, root_link, tip_link):
    """Walk from tip to root through parent joints, then reverse the result."""
    by_child = {}
    for name, joint in joints.items():
        child = joint["child"]
        if child in by_child:
            raise ValueError(f"Link {child!r} has more than one parent joint")
        by_child[child] = name

    chain = []
    seen = set()
    link = tip_link
    while link != root_link:
        if link in seen or link not in by_child:
            raise ValueError(f"No valid chain from {root_link!r} to {tip_link!r}")
        seen.add(link)
        name = by_child[link]
        chain.append(name)
        link = joints[name]["parent"]

    return list(reversed(chain))


def extract_model(urdf_path, root_link, tcp_link, lift_joint):
    raw_urdf = Path(urdf_path).read_bytes()
    robot = ET.fromstring(raw_urdf)
    if robot.tag != "robot":
        raise ValueError("Expected a URDF with a <robot> root element")

    links = {element.attrib["name"] for element in robot.findall("link")}
    for name in (root_link, tcp_link):
        if name not in links:
            raise ValueError(f"Link {name!r} is missing from the URDF")

    elements = robot.findall("joint")
    joints = {element.attrib["name"]: read_joint(element) for element in elements}
    if len(joints) != len(elements):
        raise ValueError("Duplicate joint names in URDF")

    chain = find_chain(joints, root_link, tcp_link)
    if tuple(name for name in chain if name in ARM_JOINTS) != ARM_JOINTS:
        raise ValueError("TCP chain does not contain the seven arm joints in order")
    if lift_joint not in chain or joints[lift_joint]["type"] != "prismatic":
        raise ValueError("Expected the lower lift joint on the TCP chain")

    return {
        "schema_version": 1,
        "robot_name": robot.attrib["name"],
        "source": {
            "filename": Path(urdf_path).name,
            "sha256": hashlib.sha256(raw_urdf).hexdigest(),
        },
        "root_link": root_link,
        "tcp_link": tcp_link,
        "lift_driver_joint": lift_joint,
        "arm_joint_order": list(ARM_JOINTS),
        "tcp_chain": chain,
        "joints": joints,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("urdf", type=Path, help="Expanded URDF file")
    parser.add_argument("output", type=Path, help="Output model JSON")
    parser.add_argument("--root-link", default="base_link")
    parser.add_argument("--tcp-link", default="gripper_tcp")
    parser.add_argument("--lift-joint", default="lift_0_lower_joint")
    args = parser.parse_args()

    if args.urdf.resolve() == args.output.resolve():
        parser.error("URDF and JSON output must be separate files")

    model = extract_model(args.urdf, args.root_link, args.tcp_link, args.lift_joint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()