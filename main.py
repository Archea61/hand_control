"""
Hand gesture mouse controller with relative movement, GUI, interactive sliders, persistent settings, improved smoothing, and reliable gesture detection.

Features:
- Gestures for mouse control.
- Relative cursor movement with double-stage smoothing (EMA + median) and deadzone.
- Correct forward/back gestures (thumb up/down + fist).
- Middle click: pinky + thumb pinch.
- GUI with camera feed and gesture indicators.
- Interactive sliders (trackbars) to tune sensitivity, smoothing, thresholds, and deadzone in real time.
- Settings are saved to a JSON file and restored on next launch.

"""

import sys
import time
import math
import json
import os
from collections import deque

import cv2
import numpy as np
import mediapipe as mp
import pyautogui

SETTINGS_FILE = "hand_mouse_settings.json"

# Default settings
SETTINGS = {
    "MOVE_SENSITIVITY": 2.0,
    "PINCH_THRESHOLD": 40,
    "FOLD_THRESHOLD": 60,
    "POS_SMOOTHING": 0.5,
    "DEADZONE": 5,
    "CAM_WIDTH": 1280,
    "CAM_HEIGHT": 720
}

GESTURE_COOLDOWN = 0.5
MAX_MOVE_PER_FRAME = 80
STABILITY_FRAMES = 4

pyautogui.FAILSAFE = False

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Load settings from file
def load_settings():
    global SETTINGS
    if os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, "r") as f:
                data = json.load(f)
                SETTINGS.update(data)
        except Exception as e:
            print("Warning: could not load settings:", e)

def save_settings():
    try:
        with open(SETTINGS_FILE, "w") as f:
            json.dump(SETTINGS, f, indent=4)
    except Exception as e:
        print("Warning: could not save settings:", e)

# Helper functions
def dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def all_fingers_touching(lm, w, h, thresh):
    thumb = (int(lm[4].x * w), int(lm[4].y * h))
    fingers = [8, 12, 16, 20]
    return all(dist((int(lm[i].x*w), int(lm[i].y*h)), thumb) < thresh for i in fingers)

def fingers_folded(lm, w, h, fold_thresh):
    tips = [8, 12, 16, 20]
    base_y = int(lm[0].y * h)
    return all(int(lm[i].y * h) > base_y - fold_thresh for i in tips)

# Trackbar callback
def nothing(x):
    pass

def main():
    global SETTINGS

    load_settings()

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, SETTINGS["CAM_WIDTH"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SETTINGS["CAM_HEIGHT"])

    if not cap.isOpened():
        print("Error: cannot open camera")
        sys.exit(1)

    prev_pos = None
    filtered_dx, filtered_dy = 0.0, 0.0
    dx_buffer, dy_buffer = deque(maxlen=5), deque(maxlen=5)

    mouse_down = False
    last_gesture_time = 0
    current_gesture = ""
    gesture_stability = {}

    # Create window and trackbars
    cv2.namedWindow('Hand Gesture Mouse')
    cv2.createTrackbar('Sensitivity x10', 'Hand Gesture Mouse', int(SETTINGS["MOVE_SENSITIVITY"]*10), 50, nothing)
    cv2.createTrackbar('Pinch Thresh', 'Hand Gesture Mouse', SETTINGS["PINCH_THRESHOLD"], 100, nothing)
    cv2.createTrackbar('Fold Thresh', 'Hand Gesture Mouse', SETTINGS["FOLD_THRESHOLD"], 150, nothing)
    cv2.createTrackbar('Smooth x100', 'Hand Gesture Mouse', int(SETTINGS["POS_SMOOTHING"]*100), 100, nothing)
    cv2.createTrackbar('Deadzone', 'Hand Gesture Mouse', SETTINGS["DEADZONE"], 20, nothing)

    with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6
    ) as hands:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(frame_rgb)

            h, w, _ = frame.shape
            gesture_text = ""

            # Update parameters from sliders
            SETTINGS["MOVE_SENSITIVITY"] = cv2.getTrackbarPos('Sensitivity x10', 'Hand Gesture Mouse') / 10.0
            SETTINGS["PINCH_THRESHOLD"] = cv2.getTrackbarPos('Pinch Thresh', 'Hand Gesture Mouse')
            SETTINGS["FOLD_THRESHOLD"] = cv2.getTrackbarPos('Fold Thresh', 'Hand Gesture Mouse')
            SETTINGS["POS_SMOOTHING"] = cv2.getTrackbarPos('Smooth x100', 'Hand Gesture Mouse') / 100.0
            SETTINGS["DEADZONE"] = cv2.getTrackbarPos('Deadzone', 'Hand Gesture Mouse')

            if result.multi_hand_landmarks:
                hand = result.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                lm = hand.landmark

                thumb_tip = (int(lm[4].x * w), int(lm[4].y * h))
                index_tip = (int(lm[8].x * w), int(lm[8].y * h))
                middle_tip = (int(lm[12].x * w), int(lm[12].y * h))
                ring_tip = (int(lm[16].x * w), int(lm[16].y * h))
                pinky_tip = (int(lm[20].x * w), int(lm[20].y * h))

                now = time.time()

                # Cursor movement: middle + thumb pinch
                if dist(middle_tip, thumb_tip) < SETTINGS["PINCH_THRESHOLD"]:
                    gesture_text = "Move Cursor"
                    if prev_pos is not None:
                        dx = middle_tip[0] - prev_pos[0]
                        dy = middle_tip[1] - prev_pos[1]

                        # exponential smoothing
                        alpha = SETTINGS["POS_SMOOTHING"]
                        filtered_dx = filtered_dx * (1 - alpha) + dx * alpha
                        filtered_dy = filtered_dy * (1 - alpha) + dy * alpha

                        dx_buffer.append(filtered_dx)
                        dy_buffer.append(filtered_dy)

                        if len(dx_buffer) >= 3:
                            mdx = np.median(dx_buffer)
                            mdy = np.median(dy_buffer)
                        else:
                            mdx, mdy = filtered_dx, filtered_dy

                        # apply deadzone
                        if abs(mdx) < SETTINGS["DEADZONE"]:
                            mdx = 0
                        if abs(mdy) < SETTINGS["DEADZONE"]:
                            mdy = 0

                        # clamp
                        mdx = max(-MAX_MOVE_PER_FRAME, min(MAX_MOVE_PER_FRAME, mdx))
                        mdy = max(-MAX_MOVE_PER_FRAME, min(MAX_MOVE_PER_FRAME, mdy))

                        if mdx != 0 or mdy != 0:
                            pyautogui.moveRel(mdx*SETTINGS["MOVE_SENSITIVITY"],
                                              mdy*SETTINGS["MOVE_SENSITIVITY"])
                    prev_pos = middle_tip
                else:
                    prev_pos = middle_tip

                # Left click: index + thumb pinch
                if dist(index_tip, thumb_tip) < SETTINGS["PINCH_THRESHOLD"]:
                    gesture_text = "Left Click"
                    if not mouse_down:
                        pyautogui.mouseDown()
                        mouse_down = True
                else:
                    if mouse_down:
                        pyautogui.mouseUp()
                        mouse_down = False

                # Right click: ring + thumb pinch
                if dist(ring_tip, thumb_tip) < SETTINGS["PINCH_THRESHOLD"]:
                    gesture_text = "Right Click"
                    if now - last_gesture_time > GESTURE_COOLDOWN:
                        pyautogui.click(button='right')
                        last_gesture_time = now

                # Middle click: pinky + thumb pinch
                if dist(pinky_tip, thumb_tip) < SETTINGS["PINCH_THRESHOLD"]:
                    gesture_text = "Middle Click"
                    if now - last_gesture_time > GESTURE_COOLDOWN:
                        pyautogui.click(button='middle')
                        last_gesture_time = now

                # Forward/back with thumb up/down and fist
                thumb_base = (int(lm[2].x * w), int(lm[2].y * h))
                if fingers_folded(lm, w, h, SETTINGS["FOLD_THRESHOLD"]):
                    if thumb_tip[1] < thumb_base[1] - 50:
                        gesture_text = "Forward"
                        if now - last_gesture_time > GESTURE_COOLDOWN:
                            pyautogui.hotkey('browserforward')
                            last_gesture_time = now
                    elif thumb_tip[1] > thumb_base[1] + 50:
                        gesture_text = "Back"
                        if now - last_gesture_time > GESTURE_COOLDOWN:
                            pyautogui.hotkey('browserback')
                            last_gesture_time = now

            else:
                prev_pos = None
                mouse_down = False

            if gesture_text:
                current_gesture = gesture_text
            cv2.putText(frame, f"Gesture: {current_gesture}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.imshow('Hand Gesture Mouse', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    save_settings()

if __name__ == '__main__':
    main()
