import unittest

import cv2
import numpy as np

from tube_grabber.core.errors import VisionError
from tube_grabber.core.models import CameraIntrinsics, Pixel
from tube_grabber.vision.position import solve_rack_pose
from tube_grabber.vision.rack_calibration import RackSlotCalibration


class PlanarRackPoseTests(unittest.TestCase):
    def test_tilted_distorted_rack_recovers_all_twelve_slot_centers_in_mm(self) -> None:
        width, length = 65.0, 190.0
        camera = np.array([[820.0, 0, 632], [0, 790, 355], [0, 0, 1]])
        distortion = (-0.1, 0.02, 0.001, -0.0005, 0.003)
        intrinsics = CameraIntrinsics(820, 790, 632, 355, "brown_conrady", distortion)
        rvec = np.array([0.31, -0.22, 0.15])
        translation = np.array([-75.0, -22.0, 460.0])
        corners = np.array([(0, 0, 0), (length, 0, 0), (length, width, 0), (0, width, 0)])
        pixels, _ = cv2.projectPoints(corners, rvec, translation, camera, np.array(distortion))
        measured = [Pixel(*point) for point in pixels.reshape(4, 2)]
        pose = solve_rack_pose(measured, length, width, intrinsics)
        grid = RackSlotCalibration("rack_1", 2, 6, Pixel(0.1, 0.2), Pixel(0.85, 0.8))
        rotation, _ = cv2.Rodrigues(rvec)
        self.assertLess(pose.reprojection_rms_px, 1e-5)
        np.testing.assert_allclose(pose.camera_from_rack[:3, 3], translation, atol=1e-5)
        slots = pose.slot_centers_camera_mm(grid)
        self.assertEqual(len(slots), 12)
        for address, point in slots.items():
            rack_point = [
                length * (0.1 + 0.15 * (address.column - 1)),
                width * (0.2 + 0.6 * (address.row - 1)),
                0.0,
            ]
            np.testing.assert_allclose(point, rotation @ rack_point + translation, atol=1e-5)

    def test_crossed_corners_are_rejected(self) -> None:
        crossed = [Pixel(1, 1), Pixel(8, 5), Pixel(8, 1), Pixel(1, 5)]
        with self.assertRaisesRegex(VisionError, "convex"):
            solve_rack_pose(crossed, 190, 65, CameraIntrinsics(800, 800, 320, 240))
