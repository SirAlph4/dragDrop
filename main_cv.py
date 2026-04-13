import os
import sys
import time
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from dotenv import load_dotenv
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarker as hlm
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarkerResult as hlr

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
HandLandmarkerResult = mp.tasks.vision.HandLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode

load_dotenv()

os.environ["OPENCV_VIDEOIO_V4L_RANGE_NORMALIZED"] = "0"

HAND_CONNECTIONS = np.array(
    [
        [0, 1],
        [1, 2],
        [2, 3],
        [3, 4],  # Thumb
        [0, 5],
        [5, 6],
        [6, 7],
        [7, 8],  # Index
        [5, 9],
        [9, 10],
        [10, 11],
        [11, 12],  # Middle
        [9, 13],
        [13, 14],
        [14, 15],
        [15, 16],  # Ring
        [13, 17],
        [0, 17],
        [17, 18],
        [18, 19],
        [19, 20],  # Pinky & Palm
    ],
    dtype=np.int32,
)
DEVICE = int(os.getenv("CAMERA_DEVICE", 0))
BACKEND = cv2.CAP_V4L2
WIDTH = int(os.getenv("CAMERA_WIDTH", 1280))
HEIGHT = int(os.getenv("CAMERA_HEIGHT", 720))
FPS = 30
FOURCC = cv2.VideoWriter.fourcc(*"MJPG")
DRAIN_COUNT = 10
RESULT: Optional[hlr] = None


def config_handlandmark(model_path: str) -> hlm:
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.LIVE_STREAM,
        min_hand_detection_confidence=0.8,
        min_hand_presence_confidence=0.8,
        min_tracking_confidence=0.8,
        num_hands=2,
        result_callback=result_callback,
    )
    return HandLandmarker.create_from_options(options)


def open_camera() -> cv2.VideoCapture:
    """Initializes and configures the camera."""
    cap = cv2.VideoCapture(DEVICE, BACKEND)
    if not cap.isOpened():
        sys.exit(f"[ERROR] Could not open camera device {DEVICE}")

    cap.set(cv2.CAP_PROP_FOURCC, FOURCC)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS)

    # Optional: Manual Exposure for consistent framerates
    # cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)  # 1 = Manual Mode
    # cap.set(cv2.CAP_PROP_EXPOSURE, 156)

    return cap


def verify_caps(cap: cv2.VideoCapture):
    """Verifies that the camera accepted the requested settings."""
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    actual_cc = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc_str = "".join(chr((actual_cc >> 8 * i) & 0xFF) for i in range(4))

    print(f"[CAP]  Resolution : {actual_w}x{actual_h}")
    print(f"[CAP]  FPS        : {actual_fps}")
    print(f"[CAP]  FOURCC     : {fourcc_str}")

    if (actual_w, actual_h) != (WIDTH, HEIGHT):
        print(f"[WARN] Resolution mismatch — expected {WIDTH}x{HEIGHT}")
    if fourcc_str.strip() != "MJPG":
        print("[WARN] FOURCC is not MJPG — decoding may fall back to uncompressed")


def drain(cap: cv2.VideoCapture, n: int):
    """Discard n frames so the ISP auto-exposure has time to converge."""
    print(f"[INFO] Draining {n} frames for ISP stabilization...")
    for _ in range(n):
        cap.read()


# --- UTILITY FUNCTIONS ---
def compute_euclidean_distance(pt1: tuple[int, int], pt2: tuple[int, int]) -> float:
    """Generic helper for distance between two points."""
    return np.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1])


# --- PROCESSING PIPELINE ---
def process_frame(frame) -> mp.Image:
    """
    Insert your ML inference or image processing logic here.
    """
    # Example: Most ML models need RGB instead of OpenCV's default BGR
    rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(mp.ImageFormat.SRGB, data=rgb_image)
    return mp_image


def compute_euclidean_distance(pt1: tuple[int, int], pt2: tuple[int, int]) -> float:

    x1, y1 = pt1
    x2, y2 = pt2
    return np.hypot(x2 - x1, y2 - y1)


def result_callback(result: hlr, frame: mp.Image, timestamp_ms: int):
    global RESULT
    RESULT = result


def draw_overlay(frame, fps, label_text):
    """Handles all UI drawing (text, bounding boxes, lines)."""
    status_text = f"FPS: {fps}"
    cv2.putText(
        frame,
        status_text,
        (40, 50),
        cv2.FONT_HERSHEY_TRIPLEX,
        1,
        (230, 230, 230),
        1,
    )

    return frame


class Rectangle:
    def __init__(
        self,
        pos: tuple[int, int],
        size: tuple[int, int] = (100, 100),
        color: tuple[int, int, int] = (200, 0, 200),
        alpha: float = 0.5,
    ) -> None:
        # 1. Initialize persistent state
        self.cx, self.cy = pos
        self.width, self.height = size
        self.color = color
        self.alpha = alpha

    def update_pos(
        self,
        new_pos: tuple[int, int],
        update_color: bool = False,
        color: tuple[int, int, int] | None = None,
    ) -> None:
        self.cx, self.cy = new_pos
        if update_color and color:
            self.update_color(color)

    def update_color(self, color: tuple[int, int, int]) -> None:
        self.color = color

    def draw(self, frame: np.ndarray) -> None:
        x1, y1, x2, y2 = (
            self.cx - self.width,
            self.cy - self.height,
            self.cx + self.width,
            self.cy + self.height,
        )
        x_start, y_start, x_end, y_end = (
            max(0, min(x1, x2)),
            max(0, min(y1, y2)),
            min(frame.shape[1], max(x1, x2)),
            min(frame.shape[0], max(y1, y2)),
        )
        roi = frame[y_start:y_end, x_start:x_end]

        if roi.size == 0:
            return
        overlay = np.full(roi.shape, self.color, dtype=np.uint8)
        cv2.addWeighted(overlay, self.alpha, roi, 1.0 - self.alpha, 0.0, roi)


def main():
    cap = open_camera()
    verify_caps(cap)
    drain(cap, DRAIN_COUNT)

    print("[INFO] Press 'q' to quit | 's' to save a snapshot\n")

    frame_idx = 0
    pTime = time.time()
    handlandmarker = config_handlandmark("hand_landmarker.task")
    colorRec = (200, 0, 200)
    dist_close = 200

    (xRec_1, yRec_1), (width, height) = (200, 200), (100, 100)
    # Rec_1, size = (xRec_1, yRec_1), (width, height)
    # Rect_1 = Rectangle(Rec_1, size)
    rec_list = []
    for x in range(5):
        rec_list.append(Rectangle((150 + 250 * x, 200)))
    with handlandmarker:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[ERROR] cap.read() returned no frame — check USB connection")
                break

            # Calculate FPS
            cTime = time.time()
            fps = int(1 / (cTime - pTime)) if (cTime - pTime) > 0 else 0
            pTime = cTime

            frame = cv2.flip(frame, 1)
            timestamp_ms = int(time.perf_counter() * 1000)
            # 1. Process Data (ML / Vision Algorithms)
            mp_image = process_frame(frame)  # return mp image

            handlandmarker.detect_async(mp_image, timestamp_ms)

            # cv2.rectangle(
            #     frame,
            #     (xRec_1 - width, yRec_1 - height),
            #     (xRec_1 + width, yRec_1 + height),
            #     colorRec,
            #     cv2.FILLED,
            # )
            # Rect_1.draw(frame)
            #
            for rect in rec_list:
                rect.draw(frame)
            label_text = ""
            if RESULT is not None and RESULT.hand_landmarks:
                h, w, _ = HEIGHT, WIDTH, None
                wh_matrix = np.array([w, h], dtype=np.float32)

                for i, hand_landmarks in enumerate(RESULT.hand_landmarks):
                    # 1. Extract normalized floats [0.0, 1.0] quickly
                    raw_pts = np.array(
                        [(lm.x, lm.y) for lm in hand_landmarks], dtype=np.float32
                    )

                    # 2. Vectorized coordinate projection (Fast matrix multiplication)
                    pixel_pts = (raw_pts * wh_matrix).astype(np.int32)

                    x_min, y_min = np.min(pixel_pts, 0)
                    x_max, y_max = np.max(pixel_pts, 0)
                    padding = 20
                    x_min, y_min = max(0, x_min - padding), max(0, y_min - padding)
                    x_max, y_max = (
                        min(WIDTH, x_max + padding),
                        min(HEIGHT, y_max + padding),
                    )
                    hand_info = RESULT.handedness[i][0]
                    label = hand_info.category_name
                    score = hand_info.score

                    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

                    label_text = f"{label} Hand {int(score * 100)}"
                    cv2.putText(
                        frame,
                        label_text,
                        (x_min, y_max + 15),  # Anchored to top-left of box
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,  # Clean font scale
                        (255, 255, 0),  # Cyan
                        1,  # Thickness
                    )
                    # 3. NumPy Advanced Indexing: Slices the 2D points into 3D line segments
                    # Resulting tensor shape: (21_bones, 2_points_per_bone, 2_coords_per_point)
                    bone_segments = pixel_pts[HAND_CONNECTIONS]

                    # 4. Execute a single C++ call to render all 21 connections
                    cv2.polylines(
                        frame,
                        list(bone_segments.reshape(-1, 2, 1, 2)),
                        isClosed=False,
                        color=(0, 255, 0),
                        thickness=2,
                    )

                    # 5. (Optional) Draw the joint nodes
                    # OpenCV lacks a vectorized circle drawing function, so a minimal loop is required here
                    for pt in pixel_pts:
                        cv2.circle(
                            frame,
                            tuple(pt),
                            6,
                            (22, 21, 121),
                            cv2.FILLED,
                        )

                    # 6. Extract specific vectors for your Drag & Drop / Volume logic
                    thumb_tip = tuple(pixel_pts[4])
                    index_tip = tuple(pixel_pts[8])
                    middle_tip = tuple(pixel_pts[12])
                    pinky_tip = tuple(pixel_pts[20])

                    dist = compute_euclidean_distance(index_tip, thumb_tip)
                    dist_close = compute_euclidean_distance(thumb_tip, pinky_tip)
                    for rect in rec_list:
                        if (
                            rect.cx - width < index_tip[0] < rect.cx + width
                            and rect.cy - height < index_tip[1] < rect.cy + height
                        ):
                            if rect.color != (0, 200, 0):
                                rect.update_color((0, 200, 0))
                            if dist < 80:
                                rect.update_pos(index_tip)

                                if rect.color == (0, 200, 0):
                                    rect.update_color((0, 250, 0))

                        else:
                            rect.update_color(
                                (0, 200, 200) if dist < 80 else (0, 0, 200)
                            )

            if dist_close < 60:
                break

            # else:
            #     label_text = ""
            #
            # 2. Render UI / Overlay
            frame = draw_overlay(frame, fps, label_text)

            # 3. Display
            cv2.imshow("OpenCV Skeleton | q=quit  s=save", frame)
            frame_idx += 1

            # Input Handling
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                fname = f"snapshot_{frame_idx:05d}.png"
                cv2.imwrite(fname, frame)
                print(f"[SNAP] Saved {fname}")

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Camera released cleanly.")


if __name__ == "__main__":
    main()
