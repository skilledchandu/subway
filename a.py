"""
gesture_subwaysurfers.py
Robust gesture -> emulator-key bridge for Subway Surfers.

Usage:
1. Install and open Subway Surfers inside an emulator (BlueStacks/Nox).
2. Make sure the emulator window is active (focused).
3. Run: python gesture_subwaysurfers.py
4. A webcam window opens. Perform gestures while emulator is focused.
5. Press 'q' in the webcam window to quit.

Gestures mapped:
- Thumbs Up (thumb clearly up, other fingers closed) -> SPACE (Start / Jump)
- Fist Left  (fist, thumb left of wrist) -> LEFT
- Fist Right (fist, thumb right of wrist) -> RIGHT
- Fist Up (fist with thumb/index raised above wrist) -> UP
- Fist Down (fist with thumb well below wrist) -> DOWN (Roll)
- Open Hand (all fingers up) -> H (Hoverboard)
"""

import time
import math
import sys

try:
    import cv2
    import mediapipe as mp
    import pyautogui
except Exception as e:
    print("Missing required packages or failed to import:", e)
    print("Run: pip install mediapipe opencv-python pyautogui")
    sys.exit(1)

# -------------------------
# PyAutoGUI safety & tuning
# -------------------------
pyautogui.FAILSAFE = False   # avoid accidental exception when mouse in corner
pyautogui.PAUSE = 0.01

# Cooldown to avoid spamming the same key
KEY_COOLDOWN = 0.28  # seconds
last_press_time = {}

def can_press(key):
    now = time.time()
    t = last_press_time.get(key, 0)
    if now - t >= KEY_COOLDOWN:
        last_press_time[key] = now
        return True
    return False

def safe_press(key):
    try:
        if can_press(key):
            pyautogui.press(key)
            # print for debug
            print(f"[{time.strftime('%H:%M:%S')}] Pressed: {key}")
    except Exception as e:
        print("pyautogui press error:", e)

# -------------------------
# Mediapipe setup
# -------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6
)

# -------------------------
# Utility functions
# -------------------------
def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)

def is_open_hand(lm, wrist_y):
    # simple: all finger tips above wrist line
    tips = [
        lm[mp_hands.HandLandmark.INDEX_FINGER_TIP],
        lm[mp_hands.HandLandmark.MIDDLE_FINGER_TIP],
        lm[mp_hands.HandLandmark.RING_FINGER_TIP],
        lm[mp_hands.HandLandmark.PINKY_TIP],
    ]
    return all(tip.y < wrist_y - 0.02 for tip in tips)

def is_fist(lm, wrist_y):
    # simple: all finger tips below wrist line
    tips = [
        lm[mp_hands.HandLandmark.INDEX_FINGER_TIP],
        lm[mp_hands.HandLandmark.MIDDLE_FINGER_TIP],
        lm[mp_hands.HandLandmark.RING_FINGER_TIP],
        lm[mp_hands.HandLandmark.PINKY_TIP],
    ]
    return all(tip.y > wrist_y + 0.01 for tip in tips)

def is_thumb_up(lm):
    # thumb tip should be above thumb ip and thumb mcp (vertical ordering)
    thumb_tip = lm[mp_hands.HandLandmark.THUMB_TIP]
    thumb_ip  = lm[mp_hands.HandLandmark.THUMB_IP]
    thumb_mcp = lm[mp_hands.HandLandmark.THUMB_MCP]
    return (thumb_tip.y < thumb_ip.y < thumb_mcp.y)  # strictly ascending upwards

# -------------------------
# Camera init
# -------------------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # prefer DirectShow on Windows
if not cap.isOpened():
    print("ERROR: Could not open webcam. Check camera index and permissions.")
    sys.exit(1)

# Small warm-up
time.sleep(0.5)
print("Gesture controller running. Make sure emulator window is focused (click it).")
print("Press 'q' in the camera window to quit.")

# -------------------------
# Main loop
# -------------------------
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            # try a short wait and continue
            time.sleep(0.05)
            continue

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # process
        res = hands.process(frame_rgb)

        gesture_label = "No Gesture"

        if res.multi_hand_landmarks:
            hand_landmarks = res.multi_hand_landmarks[0]
            lm = hand_landmarks.landmark

            # coordinates of wrist and thumb for reference
            wrist = lm[mp_hands.HandLandmark.WRIST]
            thumb_tip = lm[mp_hands.HandLandmark.THUMB_TIP]
            index_tip = lm[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            middle_tip = lm[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]

            # draw for debug
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # detect open hand
            if is_open_hand(lm, wrist.y):
                gesture_label = "Open Hand -> H"
                safe_press('h')

            # detect thumbs up (thumb up + other fingers down)
            elif is_thumb_up(lm) and is_fist(lm, wrist.y):
                gesture_label = "Thumbs Up -> SPACE"
                safe_press('space')

            # detect fist-based controls
            elif is_fist(lm, wrist.y):
                # horizontal position of thumb relative to wrist to determine left/right
                # use normalized x coordinates (0..1). wrist.x near center ~ 0.5
                # thumb left -> x smaller than wrist.x by threshold -> left
                # thumb right -> x greater than wrist.x by threshold -> right
                x_diff = thumb_tip.x - wrist.x

                # Move left
                if x_diff < -0.08:
                    gesture_label = "Fist LEFT -> LEFT"
                    safe_press('left')

                # Move right
                elif x_diff > 0.08:
                    gesture_label = "Fist RIGHT -> RIGHT"
                    safe_press('right')
                else:
                    # If thumb around wrist x, then check vertical for jump/roll
                    # Jump: thumb or index raised substantially above wrist
                    if (thumb_tip.y < wrist.y - 0.13) or (index_tip.y < wrist.y - 0.08) or (middle_tip.y < wrist.y - 0.08):
                        gesture_label = "Fist Up -> UP (Jump)"
                        safe_press('space')  # space commonly triggers jump/start; some emulator mapping prefer 'up'
                    # Roll: thumb well below wrist
                    elif thumb_tip.y > wrist.y + 0.12:
                        gesture_label = "Fist Down -> DOWN (Roll)"
                        safe_press('down')
                    else:
                        gesture_label = "Fist (idle)"

            else:
                # small fallback: if index+middle up, treat as jump
                if index_tip.y < wrist.y - 0.08 and middle_tip.y < wrist.y - 0.08:
                    gesture_label = "Two fingers -> SPACE"
                    safe_press('space')

        # overlay debug text
        cv2.putText(frame, gesture_label, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # optionally show small instructions
        cv2.putText(frame, "Q to quit. Click emulator to focus.", (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("Subway Surfers Gesture Controller", frame)

        # quit key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("Interrupted by user")

finally:
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print("Stopped.")

