
##  Worker Safety Gear Detection — Overview

* This project detects safety gear (like helmets, vests, gloves, masks) in videos.
* It uses a YOLO model and saves a new video with boxes and labels drawn on people’s PPE.

---

##  What `app.py` Does

* Loads a YOLO model (`ppe.pt`) using the **ultralytics** library.
* Reads each frame from a video and detects PPE items.
* Draws small boxes and labels for PPE, skipping people without gear.
* Saves the final annotated video as `output.mp4`.

---

##  Key Settings in `app.py`

* `video_path`: name of the input video.
* `output_path`: name of the output video file.
* `model_name`: YOLO model file to use.
* `confidence_threshold`: how sure the model must be before drawing a box.

---

##  Requirements

* Works with **Python 3.8+** (tested on 3.8–3.10).
* Needs two packages: `ultralytics` and `opencv-python`.

Install them using:

```bash
pip install ultralytics opencv-python
```

---

##  How to Run (Local Mode)

1. Edit the variables at the top of `app.py` if needed.
2. Run the script:

   ```bash
   python app.py
   ```
3. The processed video appears as `output.mp4`.

Tip: You can also use **environment variables** instead of editing the file directly.

Example:

```bash
$env:VIDEO_PATH = 'my_video.avi'; python app.py
```

---

## WebRTC Streaming (Live Mode)

* You can stream live video instead of saving to a file.
* The HTML viewer is at `industrial-edge-insights-vision/webrtc-viewer.html`.

Steps:

1. Start your WebRTC/MediaMTX streaming server.
2. Open `webrtc-viewer.html` in your browser.
3. Connect it to your signaling server to see live detections.

---

##  Two Ways to Use

1. **Local Processing:** Run `app.py` → get a saved video with PPE boxes.
2. **WebRTC Streaming:** Stream live video → view it in a browser.

---

##  Troubleshooting

* If `ppe.pt` is missing → place it in the project folder.
* If MP4 fails to save → install ffmpeg or change codec.
* If it runs slow → use a GPU for faster inference.

---

## Next Steps

* Add command-line or environment variable support (example included).
* Add WebRTC streaming code for live video publishing.
* Write small tests to check model loading and detection.
