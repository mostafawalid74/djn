import argparse
import time
import cv2
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Run YOLO inference on camera, video, or image and SAVE the result")
    parser.add_argument("--model", required=True, help="Path to model file (e.g. my_model.engine or my_model.pt)")
    parser.add_argument("--source", default="0", help="Camera index like 0 or 1, or path to video/image")
    parser.add_argument("--resolution", default="1280x720", help="WidthxHeight, e.g. 1280x720")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference size (must match the exported engine)")
    parser.add_argument("--output", default="output.avi", help="Output video file name (camera mode)")
    parser.add_argument("--fps", type=float, default=15, help="FPS of the saved video")
    parser.add_argument("--seconds", type=float, default=0, help="Stop automatically after N seconds (0 = until Ctrl+C)")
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

        out = None  # بنعمله بعد أول فريم عشان ناخد المقاس الفعلي اللي الكاميرا بتدّيه
        frames = 0
        start = time.time()
        print("Recording... press Ctrl+C to stop.")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Error: Failed to read frame from camera.")
                    break

                results = model(frame, conf=args.conf, imgsz=args.imgsz, verbose=False)
                annotated_frame = results[0].plot()

                if out is None:
                    h, w = annotated_frame.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"XVID")
                    out = cv2.VideoWriter(args.output, fourcc, args.fps, (w, h))
                    if not out.isOpened():
                        print("Error: Could not create the output video file.")
                        break
                    print(f"Saving {w}x{h} video to {args.output}")

                out.write(annotated_frame)
                frames += 1

                if args.seconds > 0 and (time.time() - start) >= args.seconds:
                    break
        except KeyboardInterrupt:
            print("\nStopped by user.")
        finally:
            cap.release()
            if out is not None:
                out.release()

        elapsed = time.time() - start
        if frames > 0:
            print(f"Done. {frames} frames in {elapsed:.1f}s (~{frames / elapsed:.1f} FPS processing speed).")
            print(f"Saved to: {args.output}")
            print("Tip: if the video plays too fast/slow, run again with --fps set near the processing speed above.")
    else:
        # تشغيل على صورة أو فيديو وحفظ النتائج
        results = model(source, conf=args.conf, imgsz=args.imgsz, save=True)
        print("Inference finished. Check the 'runs/detect' folder for saved outputs.")


if __name__ == "__main__":
    main()
