
import os
import cv2
import time
import threading

from pathlib import Path
from datetime import datetime
from collections import deque
from flask import Flask, Response, jsonify


# ============================================================
# FLASK CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static"
)

HOST = "127.0.0.1"
PORT = 5001


# ============================================================
# VIDEO CONFIGURATION
# ============================================================

# Use VIDEO_SOURCE in your environment if you have an internet
# video URL. Otherwise, the app uses static/videos/traffic.mp4.
VIDEO_SOURCE = os.getenv(
    "VIDEO_SOURCE",
    str(BASE_DIR / "static" / "videos" / "traffic.mp4")
)

VIDEO_WIDTH = 480
JPEG_QUALITY = 60

# Run YOLO on every eighth captured frame.
DETECTION_INTERVAL = 8

# Smaller YOLO input size improves speed on CPU.
YOLO_IMAGE_SIZE = 320
YOLO_CONFIDENCE = 0.35

MODEL_NAME = "yolo11n.pt"

VEHICLE_CLASSES = {
    "car": "car",
    "motorcycle": "motorcycle",
    "bus": "bus",
    "truck": "truck",
    "bicycle": "bicycle"
}


# ============================================================
# DEMO LOCATION
# ============================================================

CAMERA_NAME = "Traffic Camera 01"
LOCATION = "TT Nagar, Bhopal, Madhya Pradesh, India"

LATITUDE = 23.2336
LONGITUDE = 77.4010


# ============================================================
# SHARED STATE
# ============================================================

state_lock = threading.Lock()
frame_lock = threading.Lock()
worker_lock = threading.Lock()

stop_event = threading.Event()

capture_thread = None
inference_thread = None

latest_frame = None
latest_frame_number = 0
latest_jpeg = None

latest_boxes = []
latest_counts = {
    "car": 0,
    "motorcycle": 0,
    "bus": 0,
    "truck": 0,
    "bicycle": 0
}

state = {
    "running": False,
    "status": "Starting",
    "source": "internet video",
    "vehicles": 0,
    "fps": 0,
    "accident": False,
    "accident_score": 0,
    "ambulance": "Standby",
    "counts": dict(latest_counts),
    "events": [],
    "last_event": None
}


# ============================================================
# EVENT LOG
# ============================================================

def add_event(message):
    event = {
        "message": message,
        "time": datetime.now().strftime("%H:%M:%S")
    }

    with state_lock:
        state["events"].append(event)

        # Keep only the latest 30 events.
        state["events"] = state["events"][-30:]
        state["last_event"] = event


# ============================================================
# VIDEO SOURCE HELPER
# ============================================================

def get_video_source():
    source = VIDEO_SOURCE.strip()

    # Allow webcam numbers such as "0".
    if source.isdigit():
        return int(source)

    return source


def open_video():
    source = get_video_source()

    cap = cv2.VideoCapture(source)

    # Reduce buffering for live camera and network streams.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    return cap


# ============================================================
# FRAME RESIZING
# ============================================================

def resize_frame(frame):
    height, width = frame.shape[:2]

    if width <= VIDEO_WIDTH:
        return frame

    ratio = VIDEO_WIDTH / float(width)
    new_height = int(height * ratio)

    return cv2.resize(
        frame,
        (VIDEO_WIDTH, new_height),
        interpolation=cv2.INTER_AREA
    )


# ============================================================
# VIDEO CAPTURE THREAD
# ============================================================

def capture_loop():
    global latest_frame
    global latest_frame_number
    global latest_jpeg

    cap = None

    try:
        cap = open_video()

        if not cap.isOpened():
            with state_lock:
                state["running"] = False
                state["status"] = (
                    "Unable to open video source. "
                    "Check VIDEO_SOURCE or traffic.mp4."
                )

            add_event("Video source could not be opened.")
            return

        source_fps = cap.get(cv2.CAP_PROP_FPS)

        if not source_fps or source_fps < 1 or source_fps > 60:
            source_fps = 25

        frame_delay = 1.0 / source_fps

        with state_lock:
            state["running"] = True
            state["status"] = "Monitoring video"

        add_event("Video monitoring started.")

        while not stop_event.is_set():

            start_time = time.perf_counter()

            success, frame = cap.read()

            # Loop local video files when they reach the end.
            if not success:
                if isinstance(get_video_source(), str):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    success, frame = cap.read()

                if not success:
                    with state_lock:
                        state["status"] = "Waiting for video frames"

                    time.sleep(0.2)
                    continue

            frame = resize_frame(frame)

            with frame_lock:
                latest_frame = frame.copy()
                latest_frame_number += 1

                current_boxes = list(latest_boxes)

            # Draw the latest available detections.
            display_frame = frame.copy()

            for box in current_boxes:
                x1, y1, x2, y2, label, confidence = box

                cv2.rectangle(
                    display_frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 220, 120),
                    2
                )

                text = f"{label} {confidence:.2f}"

                cv2.putText(
                    display_frame,
                    text,
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 220, 120),
                    2
                )

            # Encode every captured frame independently of YOLO.
            encoded, buffer = cv2.imencode(
                ".jpg",
                display_frame,
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    JPEG_QUALITY
                ]
            )

            if encoded:
                with frame_lock:
                    latest_jpeg = buffer.tobytes()

            # Keep local video playback close to its source FPS.
            elapsed = time.perf_counter() - start_time
            remaining = frame_delay - elapsed

            if remaining > 0:
                time.sleep(min(remaining, 0.05))

    except Exception as error:
        print("Video capture error:", error)

        with state_lock:
            state["status"] = "Video capture error"

        add_event("Video capture error: " + str(error))

    finally:
        if cap is not None:
            cap.release()

        with state_lock:
            state["running"] = False

            if state["status"] == "Monitoring video":
                state["status"] = "Stopped"

        add_event("Video monitoring stopped.")


# ============================================================
# YOLO DETECTION THREAD
# ============================================================

def inference_loop():
    global latest_boxes
    global latest_counts

    try:
        from ultralytics import YOLO

        print("Loading YOLO model:", MODEL_NAME)

        model = YOLO(MODEL_NAME)

        print("YOLO model loaded successfully.")

        with state_lock:
            state["status"] = "Monitoring video"

        add_event("AI vehicle detection model loaded.")

    except Exception as error:
        print("YOLO loading error:", error)

        with state_lock:
            state["status"] = "Video running - AI model unavailable"

        add_event("AI model could not be loaded: " + str(error))
        return

    last_processed_number = -1
    detection_times = deque(maxlen=20)

    while not stop_event.is_set():

        with frame_lock:
            if latest_frame is None:
                frame = None
                frame_number = -1
            else:
                frame = latest_frame.copy()
                frame_number = latest_frame_number

        if frame is None:
            time.sleep(0.05)
            continue

        # Avoid processing the same captured frame repeatedly.
        if frame_number == last_processed_number:
            time.sleep(0.01)
            continue

        # Process only every Nth captured frame.
        if frame_number % DETECTION_INTERVAL != 0:
            last_processed_number = frame_number
            time.sleep(0.005)
            continue

        last_processed_number = frame_number

        try:
            start_time = time.perf_counter()

            results = model.predict(
                frame,
                conf=YOLO_CONFIDENCE,
                imgsz=YOLO_IMAGE_SIZE,
                verbose=False
            )

            boxes_for_display = []

            counts = {
                "car": 0,
                "motorcycle": 0,
                "bus": 0,
                "truck": 0,
                "bicycle": 0
            }

            for result in results:

                if result.boxes is None:
                    continue

                for detected_box in result.boxes:

                    class_id = int(detected_box.cls[0].item())
                    confidence = float(
                        detected_box.conf[0].item()
                    )

                    class_name = result.names.get(
                        class_id,
                        str(class_id)
                    )

                    class_name = class_name.lower()

                    if class_name not in VEHICLE_CLASSES:
                        continue

                    x1, y1, x2, y2 = (
                        int(value)
                        for value in detected_box.xyxy[0].tolist()
                    )

                    label = VEHICLE_CLASSES[class_name]

                    counts[label] += 1

                    boxes_for_display.append(
                        (
                            x1,
                            y1,
                            x2,
                            y2,
                            label,
                            confidence
                        )
                    )

            elapsed = time.perf_counter() - start_time

            if elapsed > 0:
                detection_times.append(1.0 / elapsed)

            average_fps = (
                sum(detection_times) / len(detection_times)
                if detection_times else 0
            )

            with frame_lock:
                latest_boxes = boxes_for_display
                latest_counts = counts

            with state_lock:
                state["counts"] = dict(counts)
                state["vehicles"] = sum(counts.values())
                state["fps"] = round(average_fps, 1)

        except Exception as error:
            print("YOLO detection error:", error)
            time.sleep(0.1)


# ============================================================
# START WORKERS
# ============================================================

def start_worker():
    global capture_thread
    global inference_thread

    with worker_lock:

        capture_alive = (
            capture_thread is not None
            and capture_thread.is_alive()
        )

        inference_alive = (
            inference_thread is not None
            and inference_thread.is_alive()
        )

        if capture_alive or inference_alive:
            return False

        stop_event.clear()

        with state_lock:
            state["running"] = False
            state["status"] = "Starting"
            state["fps"] = 0

        capture_thread = threading.Thread(
            target=capture_loop,
            daemon=True,
            name="TrafficIQ-Capture"
        )

        inference_thread = threading.Thread(
            target=inference_loop,
            daemon=True,
            name="TrafficIQ-Inference"
        )

        # Start video capture first, then AI inference.
        capture_thread.start()
        inference_thread.start()

        return True


# ============================================================
# STOP WORKERS
# ============================================================

def stop_worker():
    stop_event.set()

    with state_lock:
        state["status"] = "Stopping"


# ============================================================
# DASHBOARD PAGE
# ============================================================

@app.route("/")
def index():
    return app.jinja_env.get_template("index.html").render(
        camera_name=CAMERA_NAME,
        location=LOCATION,
        lat=LATITUDE,
        lon=LONGITUDE
    )


# ============================================================
# MJPEG VIDEO STREAM
# ============================================================

def generate_frames():

    while True:

        with frame_lock:
            jpeg = latest_jpeg

        if jpeg is not None:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + jpeg
                + b"\r\n"
            )

        time.sleep(0.03)


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0"
        }
    )


# ============================================================
# DASHBOARD STATUS API
# ============================================================

@app.route("/api/status")
def api_status():

    with state_lock:
        response_data = {
            "running": state["running"],
            "status": state["status"],
            "source": state["source"],
            "vehicles": state["vehicles"],
            "fps": state["fps"],
            "accident": state["accident"],
            "accident_score": state["accident_score"],
            "ambulance": state["ambulance"],
            "counts": dict(state["counts"]),
            "events": list(state["events"]),
            "last_event": state["last_event"]
        }

    return jsonify(response_data)


# ============================================================
# START API
# ============================================================

@app.route("/api/start", methods=["POST"])
def api_start():

    started = start_worker()

    if started:
        return jsonify({
            "success": True,
            "message": "Monitoring started."
        })

    return jsonify({
        "success": True,
        "message": "Monitoring is already running or stopping."
    })


# ============================================================
# STOP API
# ============================================================

@app.route("/api/stop", methods=["POST"])
def api_stop():

    stop_worker()

    return jsonify({
        "success": True,
        "message": "Monitoring stop requested."
    })


# ============================================================
# DEMO ACCIDENT API
# ============================================================

@app.route("/api/demo-incident", methods=["POST"])
def demo_incident():

    with state_lock:
        state["accident"] = True
        state["accident_score"] = 95

    add_event("Demo accident incident triggered.")

    return jsonify({
        "success": True,
        "message": "Demo accident triggered."
    })


# ============================================================
# DEMO AMBULANCE DISPATCH API
# ============================================================

@app.route("/api/dispatch-demo", methods=["POST"])
def dispatch_demo():

    with state_lock:
        state["ambulance"] = "Dispatched"

    add_event("Demo ambulance dispatch initiated.")

    return jsonify({
        "success": True,
        "message": "Demo ambulance dispatched.",
        "ambulance": "Dispatched",
        "note": "Simulation only. No real ambulance was contacted."
    })


# ============================================================
# RESET API
# ============================================================

@app.route("/api/reset", methods=["POST"])
def api_reset():

    with state_lock:
        state["accident"] = False
        state["accident_score"] = 0
        state["ambulance"] = "Standby"

    add_event("Dashboard incident status reset.")

    return jsonify({
        "success": True,
        "message": "Dashboard reset."
    })


# ============================================================
# HEALTH CHECK
# ============================================================

@app.route("/health")
def health():
    return jsonify({
        "success": True,
        "application": "TrafficIQ",
        "status": "Online"
    })


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    print("=" * 55)
    print("TrafficIQ - AI Traffic Management System")
    print("=" * 55)
    print("Video source:", VIDEO_SOURCE)
    print("Dashboard: http://127.0.0.1:5001")
    print("Video feed: http://127.0.0.1:5001/video_feed")
    print("=" * 55)

    # Start monitoring automatically when the app launches.
    start_worker()

    app.run(
        host=HOST,
        port=PORT,
        debug=False,
        threaded=True,
        use_reloader=False
    )