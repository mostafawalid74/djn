#!/usr/bin/env python3
"""Jetson Nano B01 + Arducam IMX519: print 'red' when red is visible.

Uses the CSI camera through NVIDIA GStreamer (nvarguscamerasrc).
Requires the compatible IMX519 driver and OpenCV with GStreamer support.
Run: python3 jetson_imx519_red_detector.py
Stop: Ctrl+C
"""

import cv2

# Settings
SENSOR_ID = 0             # Use 1 for the second CSI camera, if connected
MIN_RED_PIXELS = 200      # Raise to reduce false detections; lower for small red objects
SHOW_PREVIEW = False      # Set to True to display live video and the red mask result


def gstreamer_pipeline():
    return (
        "nvarguscamerasrc sensor-id={} ! "
        "video/x-raw(memory:NVMM), width=(int)1920, height=(int)1080, "
        "format=(string)NV12, framerate=(fraction)30/1 ! "
        "nvvidconv flip-method=0 ! "
        "video/x-raw, width=(int)640, height=(int)360, format=(string)BGRx ! "
        "videoconvert ! video/x-raw, format=(string)BGR ! "
        "appsink drop=true max-buffers=1 sync=false"
    ).format(SENSOR_ID)


def has_red(frame):
    # OpenCV's HSV hue range is 0..179. Red wraps around both ends.
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_red = cv2.inRange(hsv, (0, 100, 70), (10, 255, 255))
    upper_red = cv2.inRange(hsv, (170, 100, 70), (179, 255, 255))
    red_mask = cv2.bitwise_or(lower_red, upper_red)

    # Discard isolated noise pixels.
    red_mask = cv2.morphologyEx(
        red_mask, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    )
    return cv2.countNonZero(red_mask) >= MIN_RED_PIXELS, red_mask


def main():
    camera = cv2.VideoCapture(gstreamer_pipeline(), cv2.CAP_GSTREAMER)
    if not camera.isOpened():
        raise RuntimeError(
            "Could not open IMX519. Check the Arducam driver, CSI cable, "
            "nvarguscamerasrc and OpenCV GStreamer support."
        )

    print("Camera ready. Looking for red... (Ctrl+C to stop)")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Failed to read a camera frame.")
                break

            red_found, red_mask = has_red(frame)
            if red_found:
                print("red", flush=True)

            if SHOW_PREVIEW:
                preview = frame.copy()
                cv2.putText(
                    preview, "RED" if red_found else "NO RED", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 0, 255) if red_found else (255, 255, 255), 2
                )
                cv2.imshow("IMX519 red detector", preview)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        camera.release()
        if SHOW_PREVIEW:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
