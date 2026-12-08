#!/bin/bash
# Run on the Jetson HOST (not inside the container).
# Starts the CSI camera stream, then runs the model inside Docker.
# Usage:  ./run_live.sh            (live view only)
#         ./run_live.sh --seconds 60
# Extra arguments are passed to test_model_video.py.

IMAGE="ultralytics/ultralytics:latest-jetson-jetpack4"
PROJECT="$HOME/project"
MODEL="my_model.engine"

# 1) Camera stream in the background (host side, GStreamer)
gst-launch-1.0 -e nvarguscamerasrc sensor-id=0 ! \
 'video/x-raw(memory:NVMM),width=1920,height=1080,framerate=30/1' ! \
 nvvidconv ! 'video/x-raw(memory:NVMM),width=1280,height=720,format=NV12' ! \
 nvv4l2h264enc insert-sps-pps=true idrinterval=30 bitrate=4000000 ! \
 h264parse ! mpegtsmux ! udpsink host=127.0.0.1 port=5000 sync=false &
CAM_PID=$!

# Stop the camera stream when this script ends (Ctrl+C or normal exit)
trap 'kill -INT $CAM_PID 2>/dev/null; sleep 1; kill $CAM_PID 2>/dev/null' EXIT

# Give the camera a moment to start streaming
sleep 3

# 2) Model inside Docker, reading the stream and serving a live web view
sudo docker run --rm -it --ipc=host --runtime=nvidia --network host \
  -v "$PROJECT":/project -w /project "$IMAGE" \
  python3 test_model_video.py --model "$MODEL" --udp 5000 --web 8080 --no-save "$@"
