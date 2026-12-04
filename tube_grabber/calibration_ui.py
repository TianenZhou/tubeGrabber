"""Interactive image-space calibration of slot anchors and display corners."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from tube_grabber.app import CameraRackObserver, TubeGrabberRuntime
from tube_grabber.config import project_path
from tube_grabber.core.errors import ConfigError, VisionError
from tube_grabber.core.models import Pixel
from tube_grabber.vision.rack_calibration import (
    RackCircleFitConfig,
    SlotCircle,
    calibrate_display_corners,
    calibrate_slot_grid,
    fit_slot_circle,
    load_rack_calibration,
    save_rack_calibration,
)


def calibrate_rack(
    runtime: TubeGrabberRuntime,
    config: dict[str, Any],
    rack_id: str,
    *,
    force: bool,
) -> int:
    """Fit and manually refine the two diagonal slot circles."""
    if runtime.mode != "real" or not isinstance(runtime.observer, CameraRackObserver):
        raise ConfigError("calibrate-rack requires runtime.mode: real")
    output = project_path(config["racks"][rack_id]["calibration_path"])
    if output.exists() and not force:
        raise ConfigError(f"rack calibration already exists: {output}; use --force")
    circle_config = _rack_circle_fit_config(config["vision"]["calibration"])
    window = f"calibrate {rack_id}: overhead circle fit"
    try:
        runtime.start(need_arm=True, need_camera=True, need_gripper=False)
        frame, stability = runtime.observer.capture_stable_pose()
        image = np.asarray(frame.color)
        confirmed: list[SlotCircle] = []
        active: SlotCircle | None = None
        dragging = False
        fit_note = "click near r1c1 to fit its circle"

        def on_mouse(
            event: int,
            x: int,
            y: int,
            flags: int,
            _data: object,
        ) -> None:
            nonlocal active, dragging, fit_note
            if len(confirmed) >= 2:
                return
            point = Pixel(float(x), float(y))
            if event == cv2.EVENT_LBUTTONDOWN:
                dragging = True
                if active is None:
                    try:
                        active = fit_slot_circle(image, point, circle_config)
                        fit_note = "auto fit ready; drag center and adjust radius"
                    except VisionError as error:
                        active = SlotCircle(
                            center=point,
                            radius_px=float(circle_config.default_radius_px),
                            automatically_fitted=False,
                        )
                        fit_note = f"auto fit failed ({error}); using manual circle"
                else:
                    active = _move_slot_circle(
                        active,
                        image,
                        center=point,
                    )
            elif event == cv2.EVENT_MOUSEMOVE and (
                dragging or flags & cv2.EVENT_FLAG_LBUTTON
            ):
                if active is not None:
                    active = _move_slot_circle(
                        active,
                        image,
                        center=point,
                    )
            elif event == cv2.EVENT_LBUTTONUP:
                dragging = False

        try:
            # One displayed pixel must equal one camera pixel for calibration.
            cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(window, on_mouse)
            while True:
                preview = image.copy()
                pose = stability.detection
                corners = np.asarray(
                    [[round(point.u), round(point.v)] for point in pose.corners],
                    dtype=np.int32,
                )
                cv2.polylines(preview, [corners], True, (255, 180, 0), 2)
                for keypoint in pose.keypoints:
                    center = (
                        int(round(keypoint.pixel.u)),
                        int(round(keypoint.pixel.v)),
                    )
                    cv2.drawMarker(
                        preview,
                        center,
                        (255, 0, 255),
                        cv2.MARKER_CROSS,
                        16,
                        2,
                    )
                    cv2.putText(
                        preview,
                        keypoint.name,
                        (center[0] + 5, center[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 0, 255),
                        1,
                        cv2.LINE_AA,
                    )
                for index, circle in enumerate(confirmed):
                    _draw_slot_circle(preview, circle, index, confirmed=True)
                if active is not None:
                    _draw_slot_circle(
                        preview,
                        active,
                        len(confirmed),
                        confirmed=False,
                    )
                calibration = None
                grid_error = ""
                if len(confirmed) == 2:
                    try:
                        calibration = calibrate_slot_grid(
                            rack_id,
                            pose,
                            confirmed[0].center,
                            confirmed[1].center,
                        )
                        for address, pixel in calibration.project_slots(pose):
                            center = (int(round(pixel.u)), int(round(pixel.v)))
                            cv2.circle(preview, center, 5, (0, 220, 0), 1)
                            cv2.putText(
                                preview,
                                f"r{address.row}c{address.column}",
                                (center[0] + 5, center[1] - 5),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.35,
                                (0, 220, 0),
                                1,
                                cv2.LINE_AA,
                            )
                    except VisionError as error:
                        calibration = None
                        grid_error = str(error)
                status = (
                    f"frames={len(stability.inlier_indices)}/"
                    f"{stability.attempted_frames} "
                    f"keypoint_spread={stability.maximum_keypoint_spread_px:.2f}px"
                )
                cv2.putText(
                    preview,
                    status,
                    (18, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                target = "r1c1" if len(confirmed) == 0 else "r2c6"
                if len(confirmed) == 2:
                    target = "both circles confirmed"
                instruction = (
                    f"target={target} | drag=center | [ ]=radius | "
                    "Enter=confirm | Backspace=undo"
                )
                cv2.putText(
                    preview,
                    instruction,
                    (18, 58),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    preview,
                    fit_note[:110],
                    (18, 86),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    preview,
                    (grid_error or "r=reset all | s=save | q=cancel")[:110],
                    (18, 112),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255) if grid_error else (0, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.imshow(window, preview)
                key = cv2.waitKeyEx(20)
                low_key = key & 0xFF
                if low_key in (ord("q"), 27):
                    raise ConfigError("rack calibration cancelled")
                if low_key == ord("r"):
                    confirmed.clear()
                    active = None
                    fit_note = "click near r1c1 to fit its circle"
                elif low_key in (8, 127):
                    if active is not None:
                        active = None
                    elif confirmed:
                        active = confirmed.pop()
                    fit_note = "circle removed; click or refine again"
                elif active is not None and low_key in (13, 10, 32):
                    confirmed.append(active)
                    active = None
                    fit_note = (
                        "click near r2c6 to fit its circle"
                        if len(confirmed) == 1
                        else "inspect the green grid, then press s to save"
                    )
                elif active is not None and low_key in (ord("["), ord("-")):
                    active = _resize_slot_circle(
                        active,
                        circle_config,
                        -1.0,
                    )
                elif active is not None and low_key in (ord("]"), ord("+")):
                    active = _resize_slot_circle(
                        active,
                        circle_config,
                        1.0,
                    )
                elif active is not None:
                    movement = _circle_key_movement(key, low_key)
                    if movement is not None:
                        active = _move_slot_circle(
                            active,
                            image,
                            du=movement[0],
                            dv=movement[1],
                        )
                if low_key == ord("s") and calibration is not None:
                    saved = save_rack_calibration(calibration, output, force=force)
                    print(
                        f"已保存 {rack_id} 双圆心标定：{saved}\n"
                        f"稳定帧={len(stability.inlier_indices)}/"
                        f"{stability.attempted_frames}，最大关键点抖动="
                        f"{stability.maximum_keypoint_spread_px:.2f}px"
                    )
                    return 0
        except cv2.error as exc:
            raise ConfigError(
                "cannot open the calibration window; run from a desktop session"
            ) from exc
        finally:
            try:
                cv2.destroyWindow(window)
            except cv2.error:
                pass
    finally:
        runtime.close()


def _rack_circle_fit_config(data: dict[str, Any]) -> RackCircleFitConfig:
    return RackCircleFitConfig(
        search_radius_px=int(data["search_radius_px"]),
        minimum_radius_px=int(data["minimum_radius_px"]),
        maximum_radius_px=int(data["maximum_radius_px"]),
        default_radius_px=int(data["default_radius_px"]),
        hough_dp=float(data["hough_dp"]),
        hough_min_distance_px=float(data["hough_min_distance_px"]),
        hough_edge_threshold=float(data["hough_edge_threshold"]),
        hough_accumulator_threshold=float(
            data["hough_accumulator_threshold"]
        ),
    )


def calibrate_corners(
    runtime: TubeGrabberRuntime,
    config: dict[str, Any],
    rack_id: str,
) -> int:
    """Teach four presentation corners relative to the detected screw plane."""
    if runtime.mode != "real" or not isinstance(runtime.observer, CameraRackObserver):
        raise ConfigError("calibrate-corners requires runtime.mode: real")
    output = project_path(config["racks"][rack_id]["calibration_path"])
    calibration = load_rack_calibration(output, rack_id)
    window = f"calibrate {rack_id}: K0-K3 display corners"
    try:
        runtime.start(need_arm=True, need_camera=True, need_gripper=False)
        frame, stability = runtime.observer.capture_stable_pose()
        image = np.asarray(frame.color)
        screw_pose = stability.detection
        taught = list(calibration.project_display_corners(screw_pose))
        active_index = 0
        dragging = False

        def on_mouse(
            event: int,
            x: int,
            y: int,
            flags: int,
            _data: object,
        ) -> None:
            nonlocal dragging
            if active_index >= 4:
                return
            if event == cv2.EVENT_LBUTTONDOWN:
                dragging = True
                taught[active_index] = Pixel(float(x), float(y))
            elif event == cv2.EVENT_MOUSEMOVE and (
                dragging or flags & cv2.EVENT_FLAG_LBUTTON
            ):
                taught[active_index] = Pixel(float(x), float(y))
            elif event == cv2.EVENT_LBUTTONUP:
                dragging = False

        try:
            cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(window, on_mouse)
            while True:
                preview = image.copy()

                # Screw centers are deliberately visible only in calibration.
                for point in screw_pose.corners:
                    center = (int(round(point.u)), int(round(point.v)))
                    cv2.drawMarker(
                        preview,
                        center,
                        (120, 120, 120),
                        cv2.MARKER_CROSS,
                        8,
                        1,
                        cv2.LINE_AA,
                    )

                taught_array = np.asarray(
                    [[round(point.u), round(point.v)] for point in taught],
                    dtype=np.int32,
                )
                cv2.polylines(
                    preview,
                    [taught_array],
                    True,
                    (255, 0, 255),
                    1,
                    cv2.LINE_AA,
                )
                for index, point in enumerate(taught):
                    center = (int(round(point.u)), int(round(point.v)))
                    color = (
                        (0, 165, 255)
                        if index == active_index
                        else (255, 0, 255)
                    )
                    cv2.circle(preview, center, 4, color, 1, cv2.LINE_AA)
                    cv2.putText(
                        preview,
                        f"K{index}",
                        (center[0] + 5, center[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        color,
                        1,
                        cv2.LINE_AA,
                    )

                result = None
                corner_error = ""
                if active_index >= 4:
                    try:
                        result = calibrate_display_corners(
                            calibration,
                            screw_pose,
                            taught,
                        )
                    except VisionError as error:
                        corner_error = str(error)

                status = (
                    f"target={'DONE' if active_index >= 4 else f'K{active_index}'} | "
                    "click/drag or I/J/K/L | Enter=confirm | Backspace=previous"
                )
                cv2.putText(
                    preview,
                    status,
                    (18, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                hint = corner_error or "R=reset | S=save after K3 | Q=cancel"
                cv2.putText(
                    preview,
                    hint[:120],
                    (18, 56),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (0, 0, 255) if corner_error else (0, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.imshow(window, preview)
                key = cv2.waitKeyEx(20)
                low_key = key & 0xFF
                if low_key in (ord("q"), 27):
                    raise ConfigError("corner calibration cancelled")
                if low_key == ord("r"):
                    taught = list(screw_pose.corners)
                    active_index = 0
                elif low_key in (8, 127):
                    active_index = max(0, active_index - 1)
                elif low_key in (13, 10, 32) and active_index < 4:
                    active_index += 1
                elif active_index < 4:
                    movement = _circle_key_movement(key, low_key)
                    if movement is not None:
                        point = taught[active_index]
                        taught[active_index] = Pixel(
                            float(
                                np.clip(
                                    point.u + movement[0], 0, image.shape[1] - 1
                                )
                            ),
                            float(
                                np.clip(
                                    point.v + movement[1], 0, image.shape[0] - 1
                                )
                            ),
                        )
                if low_key == ord("s") and result is not None:
                    saved = save_rack_calibration(result, output, force=True)
                    print(
                        f"已保存 {rack_id} 四角点展示标定：{saved}\n"
                        "底层仍为四螺丝 DET；scan 只绘制标定后的 K0-K3。"
                    )
                    return 0
        except cv2.error as exc:
            raise ConfigError(
                "cannot open the corner calibration window; run from a desktop session"
            ) from exc
        finally:
            try:
                cv2.destroyWindow(window)
            except cv2.error:
                pass
    finally:
        runtime.close()


def _draw_slot_circle(
    image: np.ndarray,
    circle: SlotCircle,
    index: int,
    *,
    confirmed: bool,
) -> None:
    center = (
        int(round(circle.center.u)),
        int(round(circle.center.v)),
    )
    color = (0, 220, 0) if confirmed else (0, 165, 255)
    cv2.circle(image, center, int(round(circle.radius_px)), color, 2)
    cv2.drawMarker(image, center, color, cv2.MARKER_CROSS, 16, 2)
    name = "r1c1" if index == 0 else "r2c6"
    cv2.putText(
        image,
        f"{name} r={circle.radius_px:.1f}px",
        (center[0] + 8, center[1] - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )


def _move_slot_circle(
    circle: SlotCircle,
    image: np.ndarray,
    *,
    center: Pixel | None = None,
    du: float = 0.0,
    dv: float = 0.0,
) -> SlotCircle:
    target = center or Pixel(circle.center.u + du, circle.center.v + dv)
    radius = circle.radius_px
    height, width = image.shape[:2]
    u = float(np.clip(target.u, radius, width - 1 - radius))
    v = float(np.clip(target.v, radius, height - 1 - radius))
    return SlotCircle(Pixel(u, v), radius, automatically_fitted=False)


def _resize_slot_circle(
    circle: SlotCircle,
    config: RackCircleFitConfig,
    change_px: float,
) -> SlotCircle:
    radius = float(
        np.clip(
            circle.radius_px + change_px,
            config.minimum_radius_px,
            config.maximum_radius_px,
        )
    )
    return SlotCircle(circle.center, radius, automatically_fitted=False)


def _circle_key_movement(
    key: int,
    low_key: int,
) -> tuple[float, float] | None:
    # waitKeyEx arrow codes vary between Linux/X11 and OpenCV backends.
    if key in (2424832, 81, 65361) or low_key == ord("j"):
        return -1.0, 0.0
    if key in (2555904, 83, 65363) or low_key == ord("l"):
        return 1.0, 0.0
    if key in (2490368, 82, 65362) or low_key == ord("i"):
        return 0.0, -1.0
    if key in (2621440, 84, 65364) or low_key == ord("k"):
        return 0.0, 1.0
    return None
