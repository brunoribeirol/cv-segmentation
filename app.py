"""
Real-time webcam segmentation using Ultralytics YOLO and OpenCV.

How it works:
- Opens the default webcam
- Runs instance segmentation on each frame
- Draws masks and labels on the frame
- Displays the result in real time

Controls:
- Press 'q' to quit
"""

from __future__ import annotations

import sys

import cv2
from ultralytics import YOLO

# MODEL_NAME = "yolov8s-seg.pt"
# MODEL_NAME = "yolov8m-seg.pt"

MODEL_NAME = "yolov8n-seg.pt"
WINDOW_NAME = "Real-Time Segmentation"


def open_camera(camera_index: int = 0) -> cv2.VideoCapture:
    """
    Open the webcam and return the capture object.

    Args:
        camera_index: Camera device index. Usually 0 for the default webcam.

    Returns:
        An opened cv2.VideoCapture object.

    Raises:
        RuntimeError: If the camera cannot be opened.
    """
    cap = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)

    if not cap.isOpened():
        raise RuntimeError(
            "Could not access the webcam. "
            "Check camera permissions or try another camera index."
        )

    return cap


def load_model(model_name: str = MODEL_NAME) -> YOLO:
    """
    Load a YOLO segmentation model.

    Args:
        model_name: Name or path of the YOLO segmentation model.

    Returns:
        A loaded YOLO model.
    """
    return YOLO(model_name)


# def run_segmentation(camera_index: int = 0, conf: float = 0.35) -> None:
# def run_segmentation(camera_index: int = 0, conf: float = 0.25) -> None:


def run_segmentation(camera_index: int = 0, conf: float = 0.5) -> None:
    """
    Start webcam segmentation loop.

    Args:
        camera_index: Webcam index.
        conf: Confidence threshold for predictions.
    """
    print(f"[INFO] Opening camera index {camera_index}")
    cap = open_camera(camera_index)

    print(f"[INFO] Loading model: {MODEL_NAME}")
    model = load_model(MODEL_NAME)

    print("[INFO] Starting real-time segmentation...")
    print("[INFO] Press 'q' to quit.")

    try:
        while True:
            success, frame = cap.read()
            if not success:
                print("[WARNING] Failed to read frame from webcam.")
                break

            results = model.predict(source=frame, conf=conf, verbose=False)
            annotated_frame = results[0].plot()

            cv2.imshow(WINDOW_NAME, annotated_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Camera released and windows closed.")


def parse_camera_index() -> int:
    """
    Parse optional camera index from command line.

    Usage:
        python app.py
        python app.py 1
    """
    if len(sys.argv) > 1:
        try:
            return int(sys.argv[1])
        except ValueError as exc:
            raise ValueError("Camera index must be an integer, e.g. 0 or 1.") from exc
    return 0


if __name__ == "__main__":
    try:
        camera_idx = parse_camera_index()
        run_segmentation(camera_index=camera_idx, conf=0.5)
    except Exception as error:
        print(f"[ERROR] {error}")
        sys.exit(1)
