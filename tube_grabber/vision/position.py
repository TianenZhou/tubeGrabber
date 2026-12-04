"""Four-corner planar PnP from the SURF prototype, in the runtime's mm units.

Input pixels follow physical K0, K1, K2, K3 order. This module consumes
corner measurements and has no dependency on a detector or a robot.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from tube_grabber.core.errors import VisionError
from tube_grabber.core.models import CameraIntrinsics, Pixel, SlotAddress
from tube_grabber.vision.rack_calibration import RackSlotCalibration


@dataclass(frozen=True)
class PlanarRackPose:
    camera_from_rack: np.ndarray
    reprojection_rms_px: float
    length_mm: float
    width_mm: float

    def slot_centers_camera_mm(
        self, grid: RackSlotCalibration
    ) -> dict[SlotAddress, np.ndarray]:
        """The grid anchors and physical dimensions must refer to the same corners."""
        result = {}
        for address, unit in grid.slot_unit_points():
            rack_point = [unit.u * self.length_mm, unit.v * self.width_mm, 0.0, 1.0]
            result[address] = (self.camera_from_rack @ rack_point)[:3]
        return result


def solve_rack_pose(
    corners: Sequence[Pixel],
    length_mm: float,
    width_mm: float,
    intrinsics: CameraIntrinsics,
) -> PlanarRackPose:
    """Estimate camera <- rack. K0 is the origin, K0→K1 is +X, K0→K3 is +Y."""
    if not np.isfinite([length_mm, width_mm]).all() or min(length_mm, width_mm) <= 0:
        raise ValueError("rack dimensions must be finite and positive")
    if len(corners) != 4:
        raise ValueError("PnP requires four ordered rack corners")
    measured = np.array([(p.u, p.v) for p in corners], dtype=np.float64)
    if not cv2.isContourConvex(measured.astype(np.float32)):
        raise VisionError("rack corners must form a convex ordered quadrilateral")
    model = np.array(
        [(0, 0, 0), (length_mm, 0, 0), (length_mm, width_mm, 0), (0, width_mm, 0)],
        dtype=np.float64,
    )
    camera = np.array(
        [[intrinsics.fx, 0, intrinsics.cx], [0, intrinsics.fy, intrinsics.cy], [0, 0, 1]],
        dtype=np.float64,
    )
    distortion = None
    if intrinsics.distortion_model != "none":
        distortion = np.asarray(intrinsics.distortion_coefficients, dtype=np.float64)
    try:
        ok, rvec, tvec = cv2.solvePnP(
            model, measured, camera, distortion, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            raise VisionError("planar PnP could not estimate a rack pose")
        rotation, _ = cv2.Rodrigues(rvec)
        projected, _ = cv2.projectPoints(model, rvec, tvec, camera, distortion)
    except cv2.error as exc:
        raise VisionError(f"invalid PnP observation: {exc}") from exc

    camera_corners = (rotation @ model.T + tvec).T
    if not np.isfinite(camera_corners).all() or np.any(camera_corners[:, 2] <= 0):
        raise VisionError("PnP solution must place the rack in front of the camera")
    residual = projected.reshape(4, 2) - measured
    rms = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
    if not np.isfinite(rms):
        raise VisionError("PnP returned a non-finite reprojection error")
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = tvec.ravel()
    return PlanarRackPose(transform, rms, length_mm, width_mm)
