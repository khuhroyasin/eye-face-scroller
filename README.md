# 👀 Eye and Face-Based Touchless Scroller

A hands-free scrolling system built with **MediaPipe Face Mesh**. It combines head-pose control, gaze tracking, blink detection (Eye Aspect Ratio) and a fatigue-detection alert.

### 👉 [Try the live web demo](https://khuhroyasin.github.io/eye-face-scroller/)

<!-- Drag a screenshot or a short demo video here while editing this file -->

## Features

- **Head-pose scrolling:** tilt your head down to scroll down, up to scroll up. More tilt means more speed.
- **Gaze tracking (experimental):** iris position relative to the eye corners controls scrolling.
- **Blink detection:** Eye Aspect Ratio (EAR) finds blinks. A deliberate long blink (about 1 second) turns scrolling on or off, hands-free.
- **Fatigue alerts:** micro-sleep (eyes closed 1.5 s or more), high PERCLOS (share of time the eyes are closed over the last minute) and frequent yawning (Mouth Aspect Ratio), with an on-screen banner and a beep.
- **Safety:** turning your head sideways pauses scrolling; closed eyes pause scrolling.
- **Personal calibration:** the system learns your neutral head position and open-eye EAR at start.

## Two versions

| Version | What it does |
|---|---|
| **Web demo** (`index.html`) | Runs in the browser and scrolls its own demo page. |
| **Desktop version** (`eye_face_scroller.py`) | Python + OpenCV + MediaPipe + PyAutoGUI. Scrolls any window on your computer. |

## How it works

1. MediaPipe Face Mesh returns 468 face landmarks plus 10 iris landmarks.
2. **EAR** = (|p2 − p6| + |p3 − p5|) / (2 · |p1 − p4|), computed from six landmarks per eye. It drops sharply when the eye closes. The "closed" threshold is set from your own open-eye EAR during calibration.
3. **Head pose** is estimated from the nose position between the eye line and the chin (pitch) and from the nose offset between the cheeks (yaw). Values are compared with your calibrated neutral pose.
4. **Gaze** is the vertical position of each iris relative to the line between the eye corners, in units of eye width.
5. A dead-zone and a ramp turn the deviation into a smooth scroll speed, so small movements do nothing.
6. **PERCLOS**, blink rate and yawn count are tracked over a sliding window to raise fatigue alerts.

## Run the desktop version

```bash
pip install mediapipe==0.10.14 "numpy<2" opencv-python==4.10.0.84 pyautogui
python eye_face_scroller.py
```

Look at the center of the screen for about 2 seconds to calibrate. Keys: `1` head, `2` gaze, `3` both, `space` scroll on/off, `c` recalibrate, `q` quit. Emergency stop: move the mouse to the top-left corner.

## Limitations

- Gaze control with a normal webcam is less accurate than head-pose control, so head mode is the default.
- Fatigue alerts are simple heuristics based on common drowsiness indicators. They are not a medical or safety-certified system.
- Works best with a well-lit face; glasses and very low light can reduce accuracy.

## Privacy

Camera video is processed only on your device. Nothing is uploaded or stored.

## Tech stack

Python, OpenCV, MediaPipe, PyAutoGUI · JavaScript, HTML Canvas, MediaPipe Tasks Vision

## Author

**Muhammad Yaseen Ali** · [@khuhroyasin](https://github.com/khuhroyasin)
