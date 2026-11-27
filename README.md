# TrafficIQ — Real - Time Traffic Management System

TrafficIQ is a real-time AI-based traffic monitoring dashboard built using Python, Flask, OpenCV, and Ultralytics YOLO. It processes a supplied traffic video, detects common road-user classes, estimates vehicle counts, displays a demo camera location, and records simulated incident and ambulance dispatch events.

## Dashboard Features

- Real-time traffic video monitoring.
- AI-based vehicle detection using YOLO.
- Vehicle counting and category breakdown.
- Possible accident alerts.
- Interactive traffic location map.
- Simulated ambulance dispatch.
- Recent activity and event history.
- Dark-themed web dashboard.

## Technologies Used

- **Python** – Main programming language.
- **Flask** – Web application framework.
- **OpenCV** – Video processing.
- **Ultralytics YOLO** – Object detection.
- **HTML, CSS and JavaScript** – Frontend dashboard.
- **Leaflet.js** – Interactive map.

## Important Limitations

- The incident flag is a **demo motion/proximity heuristic**, not a validated accident classifier. It may produce false positives and false negatives.
- The ambulance button records a **simulated dispatch only**. It does not call 112, contact an ambulance, send SMS messages, or notify emergency services.
- The fixed coordinates are illustrative for TT Nagar, Bhopal. Replace them with the real, authorized camera location before any field use.
- Use traffic footage only when you have permission and the license permits your intended use.
- The application does not automatically download random traffic videos. You must provide your own authorized video.

## Setup Instructions (Windows / VS Code)

### 1. Install the Requirements

Install:
- Python 3.10–3.13 (64-bit), subject to package compatibility.
- Visual Studio Code.

### 2. Open the Project

1. Extract the TrafficIQ project folder.
2. Open Visual Studio Code.
3. Select **File → Open Folder**.
4. Select the `TrafficIQ_Real_Time_Traffic` folder.
5. Open **Terminal → New Terminal**.

### 3. Create a Virtual Environment

Run the following commands in PowerShell:

```powershell
python -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

### 4. Install Dependencies

Run:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Add a Traffic Video

Place an authorized traffic MP4 file inside:

```text
static/videos/traffic.mp4
```

Make sure the filename is exactly `traffic.mp4`.

### 6. Run the Application

Start the Flask application:

```powershell
python app.py
```

Open Google Chrome and visit:

```text
http://127.0.0.1:5001
```

**Note:** On the first run, Ultralytics may download the YOLO model (`yolo11n.pt`). An internet connection is required if the model is not already available locally.

## Video Source

Use an openly licensed or otherwise authorized traffic surveillance MP4.

A research starting point is the AI City Challenge dataset:

https://www.aicitychallenge.org/

Check its access and licensing conditions before using any footage.

The application expects a local MP4 file for reliable replay. It does not scrape or automatically download videos from arbitrary websites.

## Change the Fixed Camera Location

The default demo location is TT Nagar, Bhopal, Madhya Pradesh, India.

To change the location, edit the following constants near the top of `app.py`:

- `CAMERA_LOCATION`
- `CAMERA_LAT`
- `CAMERA_LON`

Use the actual authorized camera coordinates before any real deployment.

If you use a `.env` configuration, ensure that your application has the required environment-variable loading support.

## Demo Workflow

1. Open the TrafficIQ dashboard in your browser.
2. Start traffic monitoring.
3. Wait for the traffic video and vehicle detection results.
4. Observe the vehicle counts and category breakdown.
5. Review any possible incident alerts.
6. Use the **Simulate Ambulance Dispatch** button to record a demo dispatch event.
7. Use **Reset Incident** to clear the current incident state.

All ambulance dispatch actions are simulated and do not contact real emergency services.

## Project Structure

```text
TrafficIQ_Real_Time_Traffic/
│
├── app.py
├── requirements.txt
├── README.md
├── .env.example
│
├── templates/
│   └── index.html
│
└── static/
    ├── css/
    │   └── style.css
    │
    └── videos/
        └── traffic.mp4
```

**Note:** The `traffic.mp4` file must be added by the user. It may not be included in the original project folder.

## Troubleshooting

### Video Not Found
- Check whether the video is inside `static/videos/`.
- Ensure the filename is exactly `traffic.mp4`.
- Confirm that the video is in a supported MP4 format.

### Could Not Load YOLO Model
- Check your internet connection during the first run.
- Confirm that the required dependencies are installed.
- Ensure the YOLO model file is available locally or can be downloaded.

### Slow Video Processing
- Use a shorter, lower-resolution MP4.
- Reduce the YOLO image size (`imgsz`) in `app.py`.
- Process fewer frames for object detection.
- Use a compatible GPU-enabled PyTorch installation if available.

### Blank Video Panel
- Check the VS Code terminal for errors.
- Confirm that OpenCV can open the video.
- Try using an H.264-encoded MP4 file.

### Port Already in Use
If port 5001 is occupied, change the port number in `app.py` and open the corresponding local URL.

## Future Enhancements

- Integration of a dedicated, validated accident-detection model.
- Improved vehicle tracking and traffic analysis.
- Traffic congestion prediction.
- Real-time CCTV/IP camera integration.
- Live traffic density monitoring.
- Secure and authorized emergency-service integration.
- Improved dashboard reporting and analytics.

## Before Any Real Deployment

TrafficIQ is an academic demonstration project and is not intended to replace professional traffic monitoring or emergency response systems.

Before real-world deployment:

- Use a validated accident-detection model and representative locally tested data.
- Add temporal tracking and human verification.
- Secure the application and implement privacy controls.
- Obtain the necessary camera permissions.
- Integrate emergency services only through an authorized and tested dispatch interface.

## Conclusion

TrafficIQ demonstrates how artificial intelligence and computer vision can support traffic monitoring through vehicle detection, vehicle counting, incident alerts, and a simulated emergency-response workflow.

The project provides a foundation for exploring intelligent traffic management systems and their potential applications in safer and more efficient transportation.