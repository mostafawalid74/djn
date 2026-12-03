import argparse
import cv2
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Run YOLO inference on camera, video, or image")
    parser.add_argument("--model", required=True, help="Path to .pt model file (e.g. my_model.pt or best.pt)")
    parser.add_argument("--source", default="0", help="Camera index like 0 or 1, or path to video/image")
    parser.add_argument("--resolution", default="1280x720", help="WidthxHeight, e.g. 1280x720")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    args = parser.parse_args()

    model = YOLO(args.model)

    # تحديد نوع المصدر (كاميرا رقمية أو مسار ملف/صورة)
    source = int(args.source) if args.source.isdigit() else args.source
    is_camera = isinstance(source, int)

    # قراءة الأبعاد المطلوبة
    try:
        width, height = map(int, args.resolution.lower().split("x"))
    except ValueError:
        width, height = 1280, 720

    if is_camera:
        cap = cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        if not cap.isOpened():
            print(f"Error: Could not open camera {source}. Try --source 1.")
            return

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to read frame from camera.")
                break

            results = model(frame, conf=args.conf, verbose=False)
            annotated_frame = results[0].plot()

            cv2.imshow("YOLO Test", annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()
    else:
        # تشغيل على صورة أو فيديو وحفظ/عرض النتائج
        results = model(source, conf=args.conf, save=True)
        print("Inference finished. Check the 'runs/detect' folder for saved outputs.")


if __name__ == "__main__":
    main()