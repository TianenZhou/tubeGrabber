"""Replay an ideal tilted rack with known geometry. Run from the repository root."""

import numpy as np

from tube_grabber.core.models import CameraIntrinsics, Pixel
from tube_grabber.vision.position import solve_rack_pose
from tube_grabber.vision.rack_calibration import RackSlotCalibration


def main() -> None:
    # Synthetic measurements: rack dimensions 180 x 70 mm, 30-degree tilt
    # about camera X, K0 at (-90, -30, 500) mm. Both rows stay visible.
    intrinsics = CameraIntrinsics(800.0, 800.0, 640.0, 360.0)
    corners = (
        Pixel(496.0, 312.0),
        Pixel(784.0, 312.0),
        Pixel(774.579439, 405.789575),
        Pixel(505.420561, 405.789575),
    )
    grid = RackSlotCalibration("example", 2, 6, Pixel(0.10, 0.25), Pixel(0.90, 0.75))
    pose = solve_rack_pose(corners, 180.0, 70.0, intrinsics)
    print(f"Corner reprojection RMS: {pose.reprojection_rms_px:.6f} px")
    print("Camera <- rack (translation in mm):")
    print(np.array2string(pose.camera_from_rack, precision=3, suppress_small=True))
    print("Slot           X (mm)    Y (mm)    Z (mm)")
    for address, (x, y, z) in pose.slot_centers_camera_mm(grid).items():
        print(f"{address.text:<12} {x:8.2f}  {y:8.2f}  {z:8.2f}")


if __name__ == "__main__":
    main()
