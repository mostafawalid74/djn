#!/usr/bin/env python3
"""Jetson Nano B01 + Arducam IMX519: detect strongly red objects.

Displays two windows:
  1. Original camera feed with a green ROI bounding box around each red object.
  2. Black-and-white ROI mask: white = detected red object, black = background.

Prints 'red' once when a red object is confirmed (3 consecutive frames).
Prints again if the object disappears for 3 frames and then returns.
Use --print-every-frame to print 'red' continuously while confirmed.

Usage:
    python3 jetson_imx519_red_roi.py
    python3 jetson_imx519_red_roi.py --min-area 400
    python3 jetson_imx519_red_roi.py --no-preview
    python3 jetson_imx519_red_roi.py --print-every-frame

Press Q in the camera preview to quit, or Ctrl+C in the terminal.
Requires an IMX519 driver exposed via nvarguscamerasrc, numpy, and
OpenCV with GStreamer and GUI support for preview.
"""

import argparse
import cv2
import numpy as np

# Conservative color thresholds retained from the improved laptop detector.
# OpenCV HSV hue is 0..179, so red wraps around the ends.
RED1_LOW, RED1_HIGH = (0, 140, 75), (7, 255, 255)
RED2_LOW, RED2_HIGH = (173, 140, 75), (179, 255, 255)

MIN_RED_CHANNEL = 90
MIN_R_MINUS_G = 60
MIN_R_MINUS_B = 55
MIN_RED_RATIO = 1.60
MIN_CR = 175

KERNEL_OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
KERNEL_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def gstreamer_pipeline(sensor_id=0, capture_width=1920, capture_height=1080,
                       display_width=640, display_height=360, framerate=30):
    """CSI capture via NVIDIA Argus; input mode must be supported by IMX519 driver."""
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), width=(int){capture_width}, "
        f"height=(int){capture_height}, format=(string)NV12, "
        f"framerate=(fraction){framerate}/1 ! "
        "nvvidconv flip-method=0 ! "
        f"video/x-raw, width=(int){display_width}, "
        f"height=(int){display_height}, format=(string)BGRx ! "
        "videoconvert ! video/x-raw, format=(string)BGR ! "
        "appsink drop=true max-buffers=1 sync=false"
    )


def red_mask_for(frame):
    """Strict red mask that also suppresses many skin/brown false positives."""
    blurred = cv2.GaussianBlur(frame, (5, 5), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    hsv_red = cv2.bitwise_or(
        cv2.inRange(hsv, RED1_LOW, RED1_HIGH),
        cv2.inRange(hsv, RED2_LOW, RED2_HIGH),
    )

    b, g, r = cv2.split(blurred)
    # Signed arithmetic avoids overflow when subtracting 8-bit channels.
    b16, g16, r16 = (v.astype(np.int16) for v in (b, g, r))
    strong_red = (
        (r16 >= MIN_RED_CHANNEL)
        & ((r16 - g16) >= MIN_R_MINUS_G)
        & ((r16 - b16) >= MIN_R_MINUS_B)
        & (r16 >= MIN_RED_RATIO * (g16 + 1))
    )
    cr = cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb)[:, :, 1]
    strong_red &= cr >= MIN_CR

    mask = cv2.bitwise_and(hsv_red, strong_red.astype(np.uint8) * 255)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL_OPEN)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL_CLOSE)


def detect_red_rois(frame, min_area):
    """Return black/white filled ROI mask and list of bounding rectangles."""
    raw_mask = red_mask_for(frame)
    contours, _ = cv2.findContours(raw_mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    roi_mask = np.zeros_like(raw_mask)  # black background, even when no red
    boxes = []

    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        boxes.append((x, y, w, h))
        # White = the actual connected red region, not the whole bounding box.
        cv2.drawContours(roi_mask, [contour], -1, 255, thickness=cv2.FILLED)

    return roi_mask, boxes


def main():
    parser = argparse.ArgumentParser(description="IMX519 live red detector with ROI mask")
    parser.add_argument("--sensor-id", type=int, default=0)
    parser.add_argument("--min-area", type=int, default=800,
                        help="Minimum connected red region area in processing pixels")
    parser.add_argument("--confirm-frames", type=int, default=3,
                        help="Consecutive frames before red is confirmed")
    parser.add_argument("--no-preview", action="store_true",
                        help="Do not create OpenCV windows (e.g. when connected via SSH)")
    parser.add_argument("--print-every-frame", action="store_true",
                        help="Print 'red' every frame while detected, instead of once per event")
    args = parser.parse_args()

    if args.min_area < 1 or args.confirm_frames < 1:
        parser.error("--min-area and --confirm-frames must be >= 1")

    cap = cv2.VideoCapture(gstreamer_pipeline(sensor_id=args.sensor_id),
                           cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        raise RuntimeError(
            "Could not open IMX519. Check CSI cable, Arducam driver, "
            "nvarguscamerasrc, supported camera mode, and OpenCV GStreamer support."
        )

    seen = 0
    missing = 0
    announced = False
    print("IMX519 ready. Looking for red. Press Q or Ctrl+C to stop.", flush=True)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera frame read failed.", flush=True)
                break

            roi_mask, boxes = detect_red_rois(frame, args.min_area)
            if boxes:
                seen += 1
                missing = 0
            else:
                missing += 1
                seen = 0

            confirmed = bool(boxes) and seen >= args.confirm_frames

            if confirmed:
                if args.print_every_frame or not announced:
                    print("red", flush=True)
                announced = True
            if missing >= args.confirm_frames:
                announced = False

            if not args.no_preview:
                display = frame.copy()
                for x, y, w, h in boxes:
                    cv2.rectangle(display, (x, y), (x + w - 1, y + h - 1),
                                  (0, 255, 0), 2)
                    cv2.putText(display, "RED", (x, max(20, y - 7)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

                label = "RED DETECTED" if confirmed else "NO RED"
                label_color = (0, 0, 255) if confirmed else (255, 255, 255)
                cv2.putText(display, label, (15, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, label_color, 2)
                cv2.imshow("IMX519 Camera - Red Detection", display)
                cv2.imshow("Red ROI - White on Black", roi_mask)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if not args.no_preview:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
