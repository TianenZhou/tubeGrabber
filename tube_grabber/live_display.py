"""OpenCV overlays and asynchronous display of wrist-camera frames."""

from __future__ import annotations

import multiprocessing
import queue
import threading

import cv2
import numpy as np

from tube_grabber.app import CameraRackObserver
from tube_grabber.core.errors import VisionError
from tube_grabber.vision.pose_pipeline import RackVisualDetection


def draw_live_scan_overlay(
    image: np.ndarray,
    visual: RackVisualDetection,
) -> None:
    # The live/demo view intentionally exposes only the calibrated K0-K3 layer,
    # never the underlying screw boxes or centers.
    if len(visual.display_corners) == 4:
        corners = np.asarray(
            [
                [int(round(point.u)), int(round(point.v))]
                for point in visual.display_corners
            ],
            dtype=np.int32,
        )
        cv2.polylines(image, [corners], True, (255, 0, 255), 1, cv2.LINE_AA)
        for index, point in enumerate(visual.display_corners):
            center = (int(round(point.u)), int(round(point.v)))
            color = (0, 255, 255) if index == 0 else (255, 255, 0)
            cv2.circle(image, center, 5 if index == 0 else 3, color, 1, cv2.LINE_AA)
            cv2.putText(
                image,
                f"K{index}",
                (center[0] + 4, center[1] - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                color,
                1,
                cv2.LINE_AA,
            )

    for address, point in visual.projected_slots:
        center = (int(round(point.u)), int(round(point.v)))
        cv2.drawMarker(
            image,
            center,
            (255, 120, 0),
            cv2.MARKER_CROSS,
            7,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            f"r{address.row}c{address.column}",
            (center[0] + 4, center[1] - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (255, 120, 0),
            1,
            cv2.LINE_AA,
        )

    for cap in visual.caps:
        box = cap.box
        left, top = int(round(box.x1)), int(round(box.y1))
        right, bottom = int(round(box.x2)), int(round(box.y2))
        center = (int(round(box.center.u)), int(round(box.center.v)))
        cv2.rectangle(image, (left, top), (right, bottom), (0, 220, 0), 1)
        cv2.circle(image, center, 2, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(
            image,
            f"{cap.confidence:.2f}",
            (left, max(12, top - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (0, 220, 0),
            1,
            cv2.LINE_AA,
        )


def _transfer_display_process(
    window: str,
    frames: object,
    ready: object,
    errors: object,
) -> None:
    """Own all Qt/OpenCV GUI calls in a dedicated process main thread."""
    frame_queue = frames
    ready_event = ready
    error_queue = errors
    window_created = False
    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        window_created = True
        ready_event.set()
        while True:
            encoded = frame_queue.get()
            if encoded is None:
                break
            image = cv2.imdecode(
                np.frombuffer(encoded, dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            if image is None:
                continue
            cv2.imshow(window, image)
            cv2.waitKey(1)
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                raise RuntimeError("录像窗口被关闭")
    except BaseException as exc:
        try:
            error_queue.put_nowait(str(exc))
        except Exception:
            pass
        ready_event.set()
    finally:
        if window_created:
            try:
                cv2.destroyWindow(window)
                cv2.waitKey(1)
            except cv2.error:
                pass


class TransferLiveDisplay:
    """Capture/infer in a thread; render with Qt in a separate process."""

    def __init__(
        self,
        observer: CameraRackObserver,
        rack_id: str,
        device: str,
    ) -> None:
        self._observer = observer
        self._rack_id = rack_id
        self._device = device
        self._window = f"{rack_id} transfer recording | wrist camera"
        self._state_lock = threading.RLock()
        self._moving = False
        self._stop = threading.Event()
        self._error: BaseException | None = None
        context = multiprocessing.get_context("spawn")
        self._frames = context.Queue(maxsize=2)
        self._process_ready = context.Event()
        self._process_errors = context.Queue(maxsize=1)
        self._process = context.Process(
            target=_transfer_display_process,
            args=(
                self._window,
                self._frames,
                self._process_ready,
                self._process_errors,
            ),
            name="transfer-display-window",
            daemon=True,
        )
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="transfer-display-capture",
            daemon=True,
        )

    def start(self) -> None:
        self._process.start()
        if not self._process_ready.wait(timeout=30.0):
            self._stop.set()
            raise VisionError("录像显示进程启动超时")
        process_error = self._read_process_error()
        if process_error:
            raise VisionError(f"录像窗口启动失败：{process_error}")
        if not self._process.is_alive():
            raise VisionError("录像显示进程意外退出")
        self._thread.start()

    def set_moving(self, moving: bool) -> None:
        # Holding this lock through stationary inference guarantees a motion
        # command waits for the current YOLO call to finish. Once moving=True,
        # no new inference can start until the reached-pose check completes.
        with self._state_lock:
            process_error = self._read_process_error()
            if process_error:
                raise VisionError(f"录像窗口已停止：{process_error}")
            if self._error is not None:
                raise VisionError(f"录像窗口已停止：{self._error}")
            if not self._process.is_alive():
                raise VisionError("录像显示进程已退出")
            self._moving = bool(moving)

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=30.0)
        self._clear_frame_queue()
        try:
            self._frames.put_nowait(None)
        except queue.Full:
            pass
        if self._process.is_alive():
            self._process.join(timeout=10.0)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=5.0)
        self._frames.close()
        self._process_errors.close()

    def _capture_loop(self) -> None:
        try:
            while not self._stop.is_set():
                if not self._process.is_alive():
                    detail = self._read_process_error() or "显示进程意外退出"
                    raise VisionError(detail)
                with self._state_lock:
                    moving = self._moving
                    if not moving:
                        frame, visual = self._observer.capture_transfer_display(
                            self._rack_id,
                            infer=True,
                        )
                    else:
                        frame = None
                        visual = None
                if moving:
                    frame, _ = self._observer.capture_transfer_display(
                        self._rack_id,
                        infer=False,
                    )

                if frame is None:
                    continue
                preview = np.asarray(frame.color).copy()
                if visual is not None:
                    draw_live_scan_overlay(preview, visual)
                    status = (
                        f"CUDA:{self._device} LIVE | corners="
                        f"{len(visual.display_corners)} slots="
                        f"{len(visual.projected_slots)} caps={len(visual.caps)}"
                    )
                    color = (0, 220, 0)
                else:
                    status = "ARM MOVING | YOLO PAUSED | RAW WRIST VIEW"
                    color = (0, 165, 255)
                cv2.putText(
                    preview,
                    status,
                    (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    color,
                    1,
                    cv2.LINE_AA,
                )
                success, encoded = cv2.imencode(
                    ".jpg",
                    preview,
                    (cv2.IMWRITE_JPEG_QUALITY, 90),
                )
                if not success:
                    raise VisionError("录像画面 JPEG 编码失败")
                self._send_latest(encoded.tobytes())
        except BaseException as exc:
            self._error = exc

    def _send_latest(self, encoded: bytes) -> None:
        try:
            self._frames.put_nowait(encoded)
            return
        except queue.Full:
            pass
        try:
            self._frames.get_nowait()
        except queue.Empty:
            pass
        try:
            self._frames.put_nowait(encoded)
        except queue.Full:
            pass

    def _clear_frame_queue(self) -> None:
        while True:
            try:
                self._frames.get_nowait()
            except queue.Empty:
                return

    def _read_process_error(self) -> str:
        try:
            return str(self._process_errors.get_nowait())
        except queue.Empty:
            return ""
