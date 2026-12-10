import unittest

from mobile_manipulator_ik.urdf_model import find_chain


class UrdfModelTests(unittest.TestCase):
    def test_chain_follows_links_instead_of_urdf_file_order(self):
        joints = {
            "tcp_joint": {"parent": "wrist", "child": "tcp"},
            "camera_joint": {"parent": "wrist", "child": "camera"},
            "shoulder_joint": {"parent": "base", "child": "wrist"},
        }

        self.assertEqual(
            find_chain(joints, "base", "tcp"),
            ["shoulder_joint", "tcp_joint"],
        )