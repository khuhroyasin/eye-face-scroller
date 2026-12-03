"""
Eye and Face-Based Touchless Scroller (MediaPipe Face Mesh + OpenCV + PyAutoGUI)

Install: pip install mediapipe==0.10.14 "numpy<2" opencv-python==4.10.0.84 pyautogui

What it does
  - HEAD POSE : tilt your head down -> scroll down, tilt up -> scroll up (speed grows with the tilt)
  - GAZE      : look toward the bottom / top of the screen -> scroll down / up (experimental)
  - BLINK     : Eye Aspect Ratio (EAR) detects blinks. A deliberate LONG blink (about 1 sec)
                turns scrolling ON / OFF, hands-free.
  - FATIGUE   : alert (banner + beep) on micro-sleep (eyes closed 1.5 s+), high PERCLOS
                (% of time eyes are closed over the last minute) or frequent yawning.
  - SAFETY    : turning your head sideways (looking away) pauses scrolling.

How to use
  1. Run the script. Look at the CENTER of the screen for ~2 seconds (calibration).
  2. Keep your mouse pointer over the page / document you want to scroll.
  3. Tilt your head or look up / down to scroll.

Keys (click the camera window first):
  1 = head pose mode   2 = gaze mode   3 = head + gaze   space = scrolling on/off
  c = recalibrate      q = quit
Emergency stop: move your real mouse to the TOP-LEFT corner of the screen.
"""
import threading
import time
from collections import deque

import cv2
import numpy as np
import pyautogui
import mediapipe as mp

try:
    import winsound
except ImportError:          # not on Windows
    winsound = None

# ---------------- settings (tune these) ----------------
CAM_W, CAM_H = 640, 480
SMOOTH_A = 0.35          # smoothing of head / gaze values (lower = smoother)
CAL_FRAMES = 45          # frames used for calibration
EAR_RATIO = 0.72         # eyes count as closed below (this x your open-eye EAR)

HEAD_DEAD, HEAD_FULL = 0.05, 0.20    # head tilt dead-zone / tilt for full speed
GAZE_DEAD, GAZE_FULL = 0.04, 0.12    # gaze dead-zone / offset for full speed
YAW_LIMIT = 0.10         # head turned sideways more than this = "AWAY" (no scrolling)
MAX_SCROLL = 60          # scroll amount per frame at full speed
INVERT = False           # True flips the scroll direction

BLINK_MIN, BLINK_MAX = 0.05, 0.50    # seconds: normal blink
LONG_MIN, LONG_MAX = 0.60, 1.40      # seconds: deliberate long blink (toggle scrolling)
MICROSLEEP_SEC = 1.5     # eyes closed this long = alert
WINDOW = 60.0            # seconds used for PERCLOS and blink rate
PERCLOS_ALERT = 0.25     # fraction of time eyes closed in the window
YAWN_MAR, YAWN_SEC = 0.55, 1.2       # mouth opening ratio and duration of a yawn
YAWNS_ALERT = 3          # yawns in the last 5 minutes
# --------------------------------------------------------

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True    # mouse in top-left corner = emergency stop

mp_face = mp.solutions.face_mesh
mp_draw = mp.solutions.drawing_utils

R_EYE = [33, 160, 158, 133, 153, 144]     # outer, upper x2, inner, lower x2
L_EYE = [362, 385, 387, 263, 373, 380]


def P(lm, i, w, h):
    return np.array([lm[i].x * w, lm[i].y * h])


def eye_aspect_ratio(lm, idx, w, h):
    p = [P(lm, i, w, h) for i in idx]
    return (np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / \
           (2.0 * np.linalg.norm(p[0] - p[3]) + 1e-6)


def mouth_aspect_ratio(lm, w, h):
    return np.linalg.norm(P(lm, 13, w, h) - P(lm, 14, w, h)) / \
           (np.linalg.norm(P(lm, 78, w, h) - P(lm, 308, w, h)) + 1e-6)


def head_ratios(lm, w, h):
    """Simple head-pose estimate from landmarks.
    pitch ratio: nose position between the eye line and the chin (bigger = head down)
    yaw ratio:   nose offset from the middle of the cheeks (turning left / right)"""
    nose, chin = P(lm, 1, w, h), P(lm, 152, w, h)
    eyes = (P(lm, 33, w, h) + P(lm, 263, w, h)) / 2
    lc, rc = P(lm, 234, w, h), P(lm, 454, w, h)
    pitch = (nose[1] - eyes[1]) / (chin[1] - eyes[1] + 1e-6)
    yaw = (nose[0] - (lc[0] + rc[0]) / 2) / (abs(rc[0] - lc[0]) + 1e-6)
    return pitch, yaw


def gaze_vertical(lm, w, h):
    """Iris height relative to the eye-corner line, in units of eye width
    (positive = looking down). Needs refine_landmarks=True."""
    vals = []
    for iris, a, b in ((468, 33, 133), (473, 362, 263)):
        c, pa, pb = P(lm, iris, w, h), P(lm, a, w, h), P(lm, b, w, h)
        vals.append((c[1] - (pa[1] + pb[1]) / 2) / (np.linalg.norm(pa - pb) + 1e-6))
    return sum(vals) / 2


def ramp(dev, dead, full):
    """-1..1 speed from a deviation: 0 inside the dead-zone, 1 at 'full'."""
    a = abs(dev)
    if a <= dead:
        return 0.0
    return float(np.sign(dev) * min(1.0, (a - dead) / (full - dead)))


def beep(freq=1000, ms=250):
    def _b():
        if winsound:
            winsound.Beep(freq, ms)
        else:
            print("\a", end="", flush=True)
    threading.Thread(target=_b, daemon=True).start()


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
    face_mesh = mp_face.FaceMesh(max_num_faces=1, refine_landmarks=True,
                                 min_detection_confidence=0.6, min_tracking_confidence=0.6)

    cal = {"pitch": [], "yaw": [], "gaze": [], "ear": []}
    base = None
    calibrating = True
    ear_thresh = 0.20
    sm = None
    mode = 1                      # 1 head, 2 gaze, 3 both
    scrolling_on = True
    closed_since = None
    samples = deque()             # (time, eyes_closed)
    blink_times = deque()
    yawn_times = deque()
    mouth_since, yawn_latched = None, False
    last_alert = {}
    alert = {"msg": "", "until": 0.0}
    p_time = time.time()

    def trigger(kind, msg, cooldown, now):
        alert["msg"], alert["until"] = msg, now + 4.0
        if now - last_alert.get(kind, 0) > cooldown:
            last_alert[kind] = now
            beep()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            now = time.time()
            res = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            state, s = "NO FACE", 0.0
            e = mar = head_dev = gaze_dev = 0.0
            rate = None
            perclos = 0.0

            if res.multi_face_landmarks:
                face = res.multi_face_landmarks[0]
                lm = face.landmark
                mp_draw.draw_landmarks(
                    frame, face, mp_face.FACEMESH_CONTOURS, landmark_drawing_spec=None,
                    connection_drawing_spec=mp_draw.DrawingSpec(color=(80, 200, 80), thickness=1))
                mp_draw.draw_landmarks(
                    frame, face, mp_face.FACEMESH_IRISES, landmark_drawing_spec=None,
                    connection_drawing_spec=mp_draw.DrawingSpec(color=(0, 255, 255), thickness=1))

                e = (eye_aspect_ratio(lm, R_EYE, w, h) + eye_aspect_ratio(lm, L_EYE, w, h)) / 2
                mar = mouth_aspect_ratio(lm, w, h)
                pitch, yaw = head_ratios(lm, w, h)
                raw = {"pitch": pitch, "yaw": yaw, "gaze": gaze_vertical(lm, w, h)}
                sm = raw if sm is None else {k: SMOOTH_A * raw[k] + (1 - SMOOTH_A) * sm[k] for k in raw}

                if calibrating:
                    state = "CALIBRATING"
                    for k in ("pitch", "yaw", "gaze"):
                        cal[k].append(sm[k])
                    cal["ear"].append(e)
                    if len(cal["pitch"]) >= CAL_FRAMES:
                        base = {k: float(np.median(cal[k])) for k in ("pitch", "yaw", "gaze")}
                        ear_thresh = max(0.12, EAR_RATIO * float(np.percentile(cal["ear"], 75)))
                        calibrating = False
                else:
                    # ---- blink / eye closure tracking (EAR) ----
                    closed = e < ear_thresh
                    if closed:
                        if closed_since is None:
                            closed_since = now
                        if now - closed_since >= MICROSLEEP_SEC:
                            trigger("micro", "WAKE UP! Eyes closed too long", 2.5, now)
                    elif closed_since is not None:
                        dur = now - closed_since
                        if BLINK_MIN <= dur < BLINK_MAX:
                            blink_times.append(now)
                        elif LONG_MIN <= dur < LONG_MAX:
                            scrolling_on = not scrolling_on
                            beep(1400 if scrolling_on else 600, 120)
                        closed_since = None
                    samples.append((now, closed))
                    while samples and now - samples[0][0] > WINDOW:
                        samples.popleft()
                    while blink_times and now - blink_times[0] > WINDOW:
                        blink_times.popleft()

                    # ---- fatigue: PERCLOS, blink rate, yawns ----
                    span = now - samples[0][0] if samples else 0.0
                    perclos = sum(1 for _, c in samples if c) / max(1, len(samples))
                    if span >= 10:
                        rate = len(blink_times) * 60.0 / min(WINDOW, span)
                    if span >= 30 and perclos >= PERCLOS_ALERT:
                        trigger("perclos", f"FATIGUE: eyes closing often ({perclos * 100:.0f}%)", 30, now)

                    if mar > YAWN_MAR:
                        mouth_since = mouth_since or now
                        if now - mouth_since >= YAWN_SEC and not yawn_latched:
                            yawn_times.append(now)
                            yawn_latched = True
                    else:
                        mouth_since, yawn_latched = None, False
                    while yawn_times and now - yawn_times[0] > 300:
                        yawn_times.popleft()
                    if len(yawn_times) >= YAWNS_ALERT:
                        trigger("yawn", "FATIGUE: frequent yawning. Take a break!", 60, now)

                    # ---- scroll control ----
                    head_dev = (sm["pitch"] - base["pitch"]) / (abs(base["pitch"]) + 1e-6)
                    gaze_dev = sm["gaze"] - base["gaze"]
                    yaw_dev = sm["yaw"] - base["yaw"]
                    hs = ramp(head_dev, HEAD_DEAD, HEAD_FULL)       # + = head down
                    gs = ramp(gaze_dev, GAZE_DEAD, GAZE_FULL)       # + = looking down
                    want = hs if mode == 1 else gs if mode == 2 else float(np.clip(hs + gs, -1, 1))

                    if abs(yaw_dev) > YAW_LIMIT:
                        state = "AWAY"
                    elif closed:
                        state = "EYES CLOSED"
                    elif not scrolling_on:
                        state = "SCROLL OFF"
                    else:
                        s = want
                        state = "SCROLLING" if s != 0 else "READY"
                        amount = int(-s * MAX_SCROLL * (-1 if INVERT else 1))
                        if amount:
                            pyautogui.scroll(amount)
            else:
                closed_since = None
                mouth_since, yawn_latched = None, False

            # ---------------- HUD ----------------
            fps = 1.0 / max(1e-6, now - p_time)
            p_time = now
            font = cv2.FONT_HERSHEY_SIMPLEX
            col = (0, 255, 0) if state in ("SCROLLING", "READY") else (0, 200, 255)
            cv2.putText(frame, f"{state}", (10, 28), font, 0.8, col, 2)
            names = {1: "HEAD", 2: "GAZE", 3: "HEAD+GAZE"}
            cv2.putText(frame, f"Mode: {names[mode]}  |  Scroll: {'ON' if scrolling_on else 'OFF'}  |  FPS {fps:.0f}",
                        (10, 52), font, 0.5, (255, 255, 255), 1)
            if calibrating:
                pct = len(cal["pitch"]) / CAL_FRAMES
                cv2.putText(frame, "Calibrating: look at the screen center", (10, h // 2 - 10), font, 0.7, (0, 255, 255), 2)
                cv2.rectangle(frame, (10, h // 2 + 5), (10 + int(300 * pct), h // 2 + 20), (0, 255, 255), -1)
                cv2.rectangle(frame, (10, h // 2 + 5), (310, h // 2 + 20), (255, 255, 255), 1)
            else:
                lines = [f"EAR {e:.2f} (closed < {ear_thresh:.2f})   MAR {mar:.2f}",
                         f"Head {head_dev:+.2f}   Gaze {gaze_dev:+.2f}",
                         f"Blinks/min {('%.0f' % rate) if rate is not None else '--'}   PERCLOS {perclos * 100:.0f}%   Yawns(5m) {len(yawn_times)}"]
                for i, t in enumerate(lines):
                    cv2.putText(frame, t, (10, h - 60 + i * 20), font, 0.5, (0, 255, 255), 1)
                # scroll meter
                cx = w - 30
                cv2.rectangle(frame, (cx - 8, 70), (cx + 8, h - 70), (255, 255, 255), 1)
                mid = (70 + h - 70) // 2
                cv2.line(frame, (cx - 12, mid), (cx + 12, mid), (255, 255, 255), 1)
                cv2.rectangle(frame, (cx - 6, mid), (cx + 6, mid + int(s * (mid - 72))), (0, 255, 0), -1)
            if now < alert["until"]:
                cv2.rectangle(frame, (0, h // 2 - 30), (w, h // 2 + 30), (0, 0, 200), -1)
                cv2.putText(frame, alert["msg"], (15, h // 2 + 8), font, 0.75, (255, 255, 255), 2)
            cv2.putText(frame, "1/2/3 mode | space on/off | c calibrate | q quit",
                        (10, h - 8), font, 0.45, (200, 200, 200), 1)
            cv2.imshow("Eye and Face Touchless Scroller", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("c"):
                calibrating, sm = True, None
                cal = {"pitch": [], "yaw": [], "gaze": [], "ear": []}
            elif key == ord(" "):
                scrolling_on = not scrolling_on
            elif key in (ord("1"), ord("2"), ord("3")):
                mode = int(chr(key))
    except pyautogui.FailSafeException:
        print("Emergency stop (mouse in top-left corner).")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        face_mesh.close()


if __name__ == "__main__":
    main()
