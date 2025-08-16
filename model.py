import cv2
import numpy as np
import mediapipe as mp
from pynput.keyboard import Controller as KeyboardController, Key
from pynput.mouse import Controller as MouseController, Button
from collections import deque
import math
import socket
import json
import threading
import keyboard
import pyautogui

pyautogui.FAILSAFE = False

keyboard_controller = KeyboardController()
mouse = MouseController()
mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

stone_texture = cv2.imread('image.png')
grass_texture = cv2.imread('image copy.png')

if stone_texture is None:
    raise FileNotFoundError("Could not load stone texture: image.png")
if grass_texture is None:
    raise FileNotFoundError("Could not load grass texture: image copy.png")

HOST = '127.0.0.1'
PORT = 5005
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    sock.connect((HOST, PORT))
except ConnectionRefusedError:
    print(f"Warning: Could not connect to {HOST}:{PORT}. Data will not be sent.")
    sock = None

pressed_keys = set()
pressed_mouse = set()

paused = False
started = False
calibrated = False
neutral_yaw = 0
neutral_pitch = 0

def toggle_pause():
    global paused
    paused = not paused
    print("Paused" if paused else "Resumed")

def exit_app():
    global started
    started = False

keyboard.add_hotkey('p', toggle_pause)
keyboard.add_hotkey('esc', exit_app)

def finger_up(hand_landmarks, tip_id, pip_id):
    return hand_landmarks.landmark[tip_id].y < hand_landmarks.landmark[pip_id].y

def thumb_up(hand_landmarks, hand_label="Right"):
    tip = hand_landmarks.landmark[4]
    mcp = hand_landmarks.landmark[2]
    if hand_label == "Right":
        return tip.x < mcp.x
    else:
        return tip.x > mcp.x

def get_finger_states(hand_landmarks, hand_label="Right"):
    return {
        'thumb':  thumb_up(hand_landmarks, hand_label),
        'index':  finger_up(hand_landmarks, 8, 6),
        'middle': finger_up(hand_landmarks, 12, 10),
        'ring':   finger_up(hand_landmarks, 16, 14),
        'pinky':  finger_up(hand_landmarks, 20, 18)
    }

def press_key(k): 
    try:
        keyboard_controller.press(k)
        pressed_keys.add(str(k))
    except: pass

def release_key(k):
    try:
        keyboard_controller.release(k)
        pressed_keys.discard(str(k))
    except: pass

def press_mouse(btn):
    try:
        mouse.press(btn)
        pressed_mouse.add(str(btn))
    except: pass

def release_mouse(btn):
    try:
        mouse.release(btn)
        pressed_mouse.discard(str(btn))
    except: pass

def is_fist(state):
    return not any(state.values())

def is_all_extended(state):
    return all(state.values())

buffer_length = 3
gesture_buffers = {'Left': deque(maxlen=buffer_length), 'Right': deque(maxlen=buffer_length)}

cap = cv2.VideoCapture(0)
window_name = "MCGestures - Windows Nostalgia"
angle_sensitivity = 300  # Increase for more movement

screen_w, screen_h = pyautogui.size()
center_x, center_y = screen_w // 2, screen_h // 2

def draw_title_bar(img, text):
    h, w = img.shape[:2]
    cv2.rectangle(img, (0,0), (w,40), (212,208,200), -1)
    cv2.rectangle(img, (0,0), (w,40), (128,128,128), 2)
    cv2.rectangle(img, (10,8), (34,32), (0,102,204), -1)
    font = cv2.FONT_HERSHEY_DUPLEX
    text_size = cv2.getTextSize(text, font, 1, 2)[0]
    text_x = (w - text_size[0]) // 2
    cv2.putText(img, text, (text_x, 28), font, 1, (0,0,128), 2, cv2.LINE_AA)

def draw_status_bar(img, left_text, right_text):
    h, w = img.shape[:2]
    cv2.rectangle(img, (0,h-30), (w,h), (212,208,200), -1)
    cv2.rectangle(img, (0,h-30), (w,h), (128,128,128), 2)
    cv2.rectangle(img, (10,h-26), (90,h-6), (0,128,0), -1)
    cv2.rectangle(img, (10,h-26), (90,h-6), (128,128,128), 2)
    cv2.putText(img, "Start", (28,h-10), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)
    cv2.putText(img, left_text, (100,h-10), cv2.FONT_HERSHEY_PLAIN, 1.2, (0,0,128), 2, cv2.LINE_AA)
    right_size = cv2.getTextSize(right_text, cv2.FONT_HERSHEY_PLAIN, 1.2, 2)[0]
    cv2.putText(img, right_text, (w-right_size[0]-10,h-10), cv2.FONT_HERSHEY_PLAIN, 1.2, (0,0,128), 2, cv2.LINE_AA)

def draw_button(img, text, pos, size, active):
    x, y = pos
    w, h = size
    color = (0,128,255) if active else (212,208,200)
    cv2.rectangle(img, (x, y), (x+w, y+h), color, -1)
    cv2.rectangle(img, (x, y), (x+w, y+h), (128,128,128), 2)
    font = cv2.FONT_HERSHEY_DUPLEX
    text_size = cv2.getTextSize(text, font, 0.9, 2)[0]
    text_x = x + (w - text_size[0]) // 2
    text_y = y + (h + text_size[1]) // 2
    cv2.putText(img, text, (text_x, text_y), font, 0.9, (255,255,255), 2, cv2.LINE_AA)

def draw_homescreen(img):
    h, w = img.shape[:2]
    overlay = img.copy()
    # Main window
    cv2.rectangle(overlay, (w//2-200, h//2-140), (w//2+200, h//2+140), (212,208,200), -1)
    cv2.rectangle(overlay, (w//2-200, h//2-140), (w//2+200, h//2+140), (128,128,128), 3)
    # Shadow
    cv2.rectangle(overlay, (w//2-200+8, h//2-140+8), (w//2+200+8, h//2+140+8), (128,128,128), 2)
    # Fake logo
    cv2.rectangle(overlay, (w//2-40, h//2-100), (w//2+40, h//2-40), (0,102,204), -1)
    cv2.putText(overlay, "MCGestures", (w//2-120, h//2-10), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0,0,128), 2)
    cv2.putText(overlay, "Windows Nostalgia Edition", (w//2-120, h//2+30), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0,128,255), 2)
    cv2.putText(overlay, "Press Start to begin", (w//2-120, h//2+70), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0,128,0), 2)
    alpha = 0.92
    cv2.addWeighted(overlay, alpha, img, 1-alpha, 0, img)

def draw_minecraft_homescreen(img, calibrated):
    h, w = img.shape[:2]
    tile_h, tile_w = stone_texture.shape[:2]
    # Tile the stone texture across the background
    for y in range(0, h, tile_h):
        for x in range(0, w, tile_w):
            img[y:y+tile_h, x:x+tile_w] = stone_texture[:min(tile_h, h-y), :min(tile_w, w-x)]

    # Title with shadow
    title = "MCGESTURES"
    font = cv2.FONT_HERSHEY_TRIPLEX
    text_size = cv2.getTextSize(title, font, 2.2, 3)[0]
    text_x = (w - text_size[0]) // 2
    text_y = 80
    cv2.putText(img, title, (text_x+2, text_y+2), font, 2.2, (0,0,0), 5, cv2.LINE_AA)  # Shadow
    cv2.putText(img, title, (text_x, text_y), font, 2.2, (255,255,255), 3, cv2.LINE_AA)

    # Button layout
    button_w, button_h = 420, 50
    button_x = (w - button_w) // 2
    button_y_start = 150
    button_gap = 20

    draw_mc_button(img, "Start", (button_x, button_y_start), (button_w, button_h), not calibrated)
    draw_mc_button(img, "Calibrate", (button_x, button_y_start + button_h + button_gap), (button_w, button_h), calibrated)
    draw_mc_button(img, "Quit", (button_x, button_y_start + 2*(button_h + button_gap)), (button_w, button_h), False)

    # Status
    status = "Ready" if calibrated else "Please calibrate before starting"
    cv2.putText(img, status, (button_x, button_y_start + 3*(button_h + button_gap) + 30), cv2.FONT_HERSHEY_PLAIN, 2, (0,255,0), 2)

def draw_mc_button(img, text, pos, size, active):
    x, y = pos
    w, h = size
    # Button fill (gray)
    cv2.rectangle(img, (x, y), (x+w, y+h), (160,160,160), -1)
    # Button border (black)
    cv2.rectangle(img, (x, y), (x+w, y+h), (0,0,0), 3)
    # Grass border overlay (top and bottom)
    grass_top = cv2.resize(grass_texture, (w, 8), interpolation=cv2.INTER_LINEAR)
    grass_bottom = cv2.resize(grass_texture, (w, 8), interpolation=cv2.INTER_LINEAR)
    img[y:y+8, x:x+w] = grass_top
    img[y+h-8:y+h, x:x+w] = grass_bottom
    # Button text (centered, with shadow)
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_size = cv2.getTextSize(text, font, 1.3, 2)[0]
    text_x = x + (w - text_size[0]) // 2
    text_y = y + (h + text_size[1]) // 2
    cv2.putText(img, text, (text_x+2, text_y+2), font, 1.3, (0,0,0), 3, cv2.LINE_AA)  # Shadow
    cv2.putText(img, text, (text_x, text_y), font, 1.3, (255,255,255), 2, cv2.LINE_AA)

def mouse_callback(event, x, y, flags, param):
    global started, calibrated, calibrating
    w, h = 640, 480
    start_btn = (w//2-150, 260, 300, 60)
    cal_btn = (w//2-150, 340, 300, 60)
    quit_btn = (w//2-150, 420, 300, 60)
    if event == cv2.EVENT_LBUTTONDOWN:
        if start_btn[0] <= x <= start_btn[0]+start_btn[2] and start_btn[1] <= y <= start_btn[1]+start_btn[3]:
            if not calibrated:
                calibrating = True  # Force calibration before starting
            else:
                started = True
        if cal_btn[0] <= x <= cal_btn[0]+cal_btn[2] and cal_btn[1] <= y <= cal_btn[1]+cal_btn[3]:
            calibrating = True
        if quit_btn[0] <= x <= quit_btn[0]+quit_btn[2] and quit_btn[1] <= y <= quit_btn[1]+quit_btn[3]:
            cv2.destroyAllWindows()
            exit()

cv2.namedWindow(window_name)
cv2.setMouseCallback(window_name, mouse_callback)
started = False
calibrated = False
calibrating = False

while True:
    # --- HOMESCREEN ---
    if not started and not calibrating:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        draw_minecraft_homescreen(frame, calibrated)
        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1)
        if key == 27:  # ESC
            break
        continue

    # --- CALIBRATION MODE ---
    if calibrating:
        cap = cv2.VideoCapture(0)
        with mp_face.FaceMesh(max_num_faces=1, min_detection_confidence=0.5) as face_mesh:
            while calibrating:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results_face = face_mesh.process(rgb)
                if calibrating and results_face.multi_face_landmarks:
                    face_landmarks = results_face.multi_face_landmarks[0].landmark
                    nose = face_landmarks[1]
                    left_eye = face_landmarks[33]
                    right_eye = face_landmarks[263]
                    mouth_top = face_landmarks[13]
                    mouth_bottom = face_landmarks[14]
                    neutral_yaw = nose.x - (left_eye.x + right_eye.x)/2
                    neutral_pitch = nose.y - ((mouth_top.y + mouth_bottom.y)/2)
                    calibrated = True
                    calibrating = False
                    started = True  # <-- This is correct!
                cv2.putText(frame, "Look straight & hold still...", (80, 40), cv2.FONT_HERSHEY_DUPLEX, 1, (0,255,0), 2)
                cv2.imshow(window_name, frame)
                key = cv2.waitKey(1)
                if key == 27:
                    calibrating = False
                    break
        cap.release()
        continue

    # --- CAMERA MODE ---
    cap = cv2.VideoCapture(0)  # <-- Only create camera here, not after calibration!
    with mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands, \
         mp_face.FaceMesh(max_num_faces=1, min_detection_confidence=0.5) as face_mesh:
        while started:
            if paused:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                draw_title_bar(frame, window_name)
                draw_status_bar(frame, "Paused", "Press 'p' to resume | ESC to quit")
                draw_button(frame, "Stop", (30, 50), (160, 50), started)
                draw_button(frame, "Calibrate", (220, 50), (160, 50), False)
                cv2.imshow(window_name, frame)
                key = cv2.waitKey(1)
                if key == 27:
                    started = False
                    break
                continue

            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            draw_title_bar(frame, window_name)
            draw_status_bar(frame, "Press 'p' to pause | ESC to quit", "Tracking")
            draw_button(frame, "Stop", (30, 50), (160, 50), started)
            draw_button(frame, "Calibrate", (220, 50), (160, 50), False)

            gestures_detected = {'Left': "None", 'Right': "None"}
            results_hands = hands.process(rgb)

            yaw_deg = pitch_deg = 0
            # --- Head pointer movement & calibration ---
            results_face = face_mesh.process(rgb)
            pointer_x = pointer_y = None
            if calibrated and results_face.multi_face_landmarks:
                face_landmarks = results_face.multi_face_landmarks[0].landmark
                nose = face_landmarks[1]
                left_eye = face_landmarks[33]
                right_eye = face_landmarks[263]
                mouth_top = face_landmarks[13]
                mouth_bottom = face_landmarks[14]
                yaw = (nose.x - (left_eye.x + right_eye.x)/2) - neutral_yaw
                pitch = (nose.y - ((mouth_top.y + mouth_bottom.y)/2)) - neutral_pitch
                yaw_deg = yaw * angle_sensitivity
                pitch_deg = pitch * angle_sensitivity
                # Only move mouse if calibrated
                if calibrated:
                    threshold = 2
                    dx = int(yaw_deg)
                    dy = int(pitch_deg)
                    if abs(dx) > threshold or abs(dy) > threshold:
                        pyautogui.moveRel(dx, dy)
                        pointer_x = center_x + dx
                        pointer_y = center_y + dy
                    else:
                        pointer_x = center_x
                        pointer_y = center_y
                    cv2.circle(frame, (int(pointer_x), int(pointer_y)), 10, (0, 0, 255), -1)
                else:
                    yaw_deg = 0
                    pitch_deg = 0
                    cv2.putText(frame, "Please calibrate to enable head tracking!", (80, 60), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0,255,255), 2)

            # --- Finger gestures ---
            if results_hands.multi_hand_landmarks and results_hands.multi_handedness:
                for hand_landmarks, hand_handedness in zip(results_hands.multi_hand_landmarks, results_hands.multi_handedness):
                    hand_label = hand_handedness.classification[0].label
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    state = get_finger_states(hand_landmarks, hand_label)
                    gesture_name = "None"
                    if hand_label == "Right":
                        if state['index'] and state['middle'] and not any([state['thumb'], state['ring'], state['pinky']]):
                            gesture_name = "Move Forward"
                            press_key('w')
                        else:
                            release_key('w')
                        if is_fist(state):
                            gesture_name = "Move Backward"
                            press_key('s')
                        else:
                            release_key('s')
                        if state['index'] and not any([state['thumb'], state['middle'], state['ring'], state['pinky']]):
                            gesture_name = "Strafe Left"
                            press_key('a')
                        else:
                            release_key('a')
                        if state['index'] and state['thumb'] and not any([state['middle'], state['ring'], state['pinky']]):
                            gesture_name = "Strafe Right"
                            press_key('d')
                        else:
                            release_key('d')
                        if state['thumb'] and not any([state['index'], state['middle'], state['ring'], state['pinky']]):
                            gesture_name = "Jump"
                            press_key(Key.space)
                        else:
                            release_key(Key.space)
                        if state['pinky'] and not any([state['thumb'], state['index'], state['middle'], state['ring']]):
                            gesture_name = "Sneak"
                            press_key(Key.shift)
                        else:
                            release_key(Key.shift)
                        if state['thumb'] and state['pinky'] and not any([state['index'], state['middle'], state['ring']]):
                            gesture_name = "Place / Use item"
                            press_mouse(Button.right)
                        else:
                            release_mouse(Button.right)
                        if is_all_extended(state) and abs(hand_landmarks.landmark[4].x - hand_landmarks.landmark[20].x) > 0.5:
                            gesture_name = "Open Inventory"
                            press_key('e')
                        else:
                            release_key('e')
                        if state['index'] and state['middle'] and state['ring'] and not any([state['thumb'], state['pinky']]):
                            gesture_name = "Sprint"
                            press_key(Key.ctrl)
                        else:
                            release_key(Key.ctrl)

                    elif hand_label == "Left":
                        if state['index'] and state['middle'] and not state['ring']:
                            gesture_name = "Attack"
                            press_mouse(Button.left)
                        else:
                            release_mouse(Button.left)
                        if state['pinky'] and not any([state['ring'], state['middle'], state['index']]):
                            gesture_name = "Hotbar 1"; pyautogui.press('1')
                        if state['ring'] and not any([state['middle'], state['index']]):
                            gesture_name = "Hotbar 2"; pyautogui.press('2')
                        if state['middle'] and not state['index']:
                            gesture_name = "Hotbar 3"; pyautogui.press('3')
                        if state['index'] and not state['middle']:
                            gesture_name = "Hotbar 4"; pyautogui.press('4')
                        if state['thumb'] and not any([state['index'], state['middle'], state['ring'], state['pinky']]):
                            gesture_name = "Hotbar 5"; pyautogui.press('5')
                        if state['thumb'] and state['index']:
                            gesture_name = "Hotbar 6"; pyautogui.press('6')
                        if state['thumb'] and state['middle']:
                            gesture_name = "Hotbar 7"; pyautogui.press('7')
                        if state['thumb'] and state['ring']:
                            gesture_name = "Hotbar 8"; pyautogui.press('8')
                        if state['thumb'] and state['pinky']:
                            gesture_name = "Hotbar 9"; pyautogui.press('9')
                        if state['index'] and state['pinky']:
                            gesture_name = "Drop Item"; pyautogui.press('q')
                    gesture_buffers[hand_label].append(gesture_name)
                    if all(g == gesture_name for g in gesture_buffers[hand_label]):
                        gestures_detected[hand_label] = gesture_name
                    else:
                        gestures_detected[hand_label] = "None"

            # Retro gesture/status display
            y0 = 120
            for label, gesture in gestures_detected.items():
                cv2.putText(frame, f"{label}: {gesture}", (220, y0), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0,0,128), 2)
                y0 += 30
            cv2.putText(frame, f"Head Yaw: {yaw_deg:.1f}°, Pitch: {pitch_deg:.1f}°", (220, y0), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0,128,0), 2)

            data = {
                "right_hand": gestures_detected['Right'],
                "left_hand": gestures_detected['Left'],
                "yaw": yaw_deg,
                "pitch": pitch_deg,
                "pressed_keys": list(pressed_keys),
                "pressed_mouse": list(pressed_mouse)
            }
            if sock:
                try:
                    sock.sendall((json.dumps(data) + "\n").encode())
                except Exception as e:
                    print("Socket send error:", e)

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1)
            if key == 27:  # ESC
                started = False
                break

    cap.release()
cv2.destroyAllWindows()