import cv2
import mediapipe as mp
import time
import math
import numpy as np
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

# Audio Setup
try:
    devices = AudioUtilities.GetSpeakers()
    interface = devices.Activate(
        IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    audio_volume = cast(interface, POINTER(IAudioEndpointVolume))
    volRange = audio_volume.GetVolumeRange()
    minVol = volRange[0]
    maxVol = volRange[1]
except Exception as e:
    audio_volume = None
    minVol, maxVol = -65.0, 0.0

# --- Configuration & Theme ---
# UI Colors (BGR Format)
COLOR_PRIMARY = (255, 140, 0)     # Neon Blue
COLOR_SECONDARY = (200, 200, 200) # Light Gray
COLOR_ACCENT = (0, 255, 127)      # Spring Green
COLOR_BG = (20, 20, 20)           # Dark charcoal
COLOR_WARN = (0, 100, 255)        # Orange/Red

# Application & Calculator States
STATE_MENU = "MENU"
STATE_IDLE = "IDLE"     
STATE_NUM1 = "NUM1"     
STATE_NUM2 = "NUM2"     
STATE_RESULT = "RESULT" 
STATE_VOLUME = "VOLUME"

# --- Helper Functions for UI ---
def draw_transparent_rect(img, x1, y1, x2, y2, color, alpha=0.6):
    """Draws a semi-transparent background box."""
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, cv2.FILLED)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1) # Subtle border

def draw_progress_arc(img, center, radius, progress, color, thickness=4):
    """Draws a circular loading ring (progress is 0.0 to 1.0)."""
    axes = (radius, radius)
    start_angle = -90
    end_angle = int(360 * progress) - 90
    
    if end_angle > start_angle:
        cv2.ellipse(img, center, axes, 0, start_angle, end_angle, color, thickness, cv2.LINE_AA)
    # Background track
    cv2.circle(img, center, radius, (100, 100, 100), 1, cv2.LINE_AA)

# --- Logic Functions ---
def get_finger_states(hand_landmarks, hand_label):
    """Detects which fingers are currently raised based on landmarks."""
    # Thumb depends on left/right hand (Note: image is flipped, so logic is mirrored)
    is_thumb_up = False
    if hand_label == "Right": 
        is_thumb_up = hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x
    else: 
        is_thumb_up = hand_landmarks.landmark[4].x > hand_landmarks.landmark[3].x
        
    # Other fingers are checked by seeing if the fingertip is higher than the lower joint
    return {
        "thumb": is_thumb_up,
        "index": hand_landmarks.landmark[8].y < hand_landmarks.landmark[6].y,
        "middle": hand_landmarks.landmark[12].y < hand_landmarks.landmark[10].y,
        "ring": hand_landmarks.landmark[16].y < hand_landmarks.landmark[14].y,
        "pinky": hand_landmarks.landmark[20].y < hand_landmarks.landmark[18].y
    }

def decode_hand_value(fingers):
    """Converts finger states into a number (0-9) based on custom rules."""
    t, i, m, r, p = fingers["thumb"], fingers["index"], fingers["middle"], fingers["ring"], fingers["pinky"]
    
    # Custom 6-9 rules (Thumb is UP, combined with other fingers sequentially)
    if t and not (i or m or r or p): return 6
    if t and i and not (m or r or p): return 7
    if t and i and m and not (r or p): return 8
    if t and i and m and r and not p: return 9
    
    # Standard 0-5 rules
    if not t: 
        return sum([i, m, r, p]) # 0 (Fist) up to 4 fingers (No thumb)
    if t and i and m and r and p: 
        return 5 # All 5 fingers up
    
    return sum([t, i, m, r, p]) # Fallback

def get_operation_trigger(fingers):
    """Checks if the fingers match an operation gesture (+, -, *, /)"""
    t, i, m, r, p = fingers["thumb"], fingers["index"], fingers["middle"], fingers["ring"], fingers["pinky"]
    
    if t and not (i or m or r or p): return "+"             # Thumb only
    if i and not (t or m or r or p): return "-"             # Index only
    if i and m and not (t or r or p): return "*"            # Index + Middle
    if p and not (t or i or m or r): return "/"             # Pinky only
    return None

def main():
    print("--- Starting Hand Calculator Elite Pro (Clean v5) ---")
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Initialize Mediapipe Hand Tracking
    hands = mp.solutions.hands.Hands(min_detection_confidence=0.8, max_num_hands=2)
    mp_draw = mp.solutions.drawing_utils

    # App State
    state = STATE_MENU
    current_op = None 
    val1 = 0
    val2 = 0
    history_val = 0 # Holds the answer for chaining
    
    # Timing and Input states
    timer_start = 0
    last_detected_value = -1 # Used to detect if the user changed their hand value
    is_waiting_for_hands_to_clear = False 

    while cap.isOpened():
        success, img = cap.read()
        if not success: break
        
        img = cv2.flip(img, 1) # Flip for mirror effect
        h, w, c = img.shape
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)

        # Draw UI Panels
        draw_transparent_rect(img, 20, 20, 500, 100, COLOR_BG, 0.7)          # Top Status Panel
        draw_transparent_rect(img, 20, h - 80, w - 20, h - 20, COLOR_BG, 0.7) # Bottom Instruction Panel

        # Variables for this frame
        current_combined_value = 0
        detected_op = None
        
        # --- 1. Process Hands Data ---
        if results.multi_hand_landmarks:
            for idx, hand_lms in enumerate(results.multi_hand_landmarks):
                hand_label = results.multi_handedness[idx].classification[0].label 
                
                # Analyze Fingers
                fingers = get_finger_states(hand_lms, hand_label)
                digit = decode_hand_value(fingers)
                
                # Check for Operation Triggers
                op = get_operation_trigger(fingers)
                if op: detected_op = op
                
                # Positional Value (Left side = Tens place, Right side = Ones place)
                is_left_side = hand_lms.landmark[0].x < 0.5
                badge_value = digit * 10 if is_left_side else digit
                current_combined_value += badge_value
                
                # --- Drawing Details on the Hand ---
                # Draw main skeleton
                mp_draw.draw_landmarks(
                    img, hand_lms, mp.solutions.hands.HAND_CONNECTIONS,
                    mp_draw.DrawingSpec(color=COLOR_SECONDARY, thickness=2, circle_radius=2),
                    mp_draw.DrawingSpec(color=COLOR_PRIMARY, thickness=2, circle_radius=2)
                )
                
                # Draw Glowing Tips
                for tip in [4, 8, 12, 16, 20]: # Landmark indices for finger tips
                    cx, cy = int(hand_lms.landmark[tip].x * w), int(hand_lms.landmark[tip].y * h)
                    cv2.circle(img, (cx, cy), 6, COLOR_PRIMARY, cv2.FILLED)
                    cv2.circle(img, (cx, cy), 10, COLOR_PRIMARY, 1) 

                # Draw Wrist Value Badge
                wrist_x = int(hand_lms.landmark[0].x * w)
                wrist_y = int(hand_lms.landmark[0].y * h)
                badge_x, badge_y = wrist_x - 25, wrist_y + 20
                
                draw_transparent_rect(img, badge_x, badge_y, badge_x+80, badge_y+40, (50, 50, 50), 0.8)
                cv2.putText(img, str(badge_value), (badge_x+10, badge_y+30), cv2.FONT_HERSHEY_SIMPLEX, 1, COLOR_ACCENT, 2, cv2.LINE_AA)
                cv2.putText(img, "TENS" if is_left_side else "ONES", (badge_x+45, badge_y+20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_SECONDARY, 1, cv2.LINE_AA)

        # --- 2. Evaluate State Machine based on Hands Data ---
        status_msg = ""
        instruction_msg = ""
        target_hold_time = 3.0 
        
        # Check if the screen is clear of hands or fingers are folded (fist)
        hands_are_clear = (results.multi_hand_landmarks is None or current_combined_value == 0)

        # STATE: Menu - Choosing the app mode
        if state == STATE_MENU:
            status_msg = "Select Mode"
            instruction_msg = "Hold Pinch: T+Index=Vol | T+Middle=Calci"
            
            if results.multi_hand_landmarks:
                hand_lms = results.multi_hand_landmarks[0]
                
                # Check Thumb (4), Index (8), Middle (12) distances
                x_t, y_t = int(hand_lms.landmark[4].x * w), int(hand_lms.landmark[4].y * h)
                x_i, y_i = int(hand_lms.landmark[8].x * w), int(hand_lms.landmark[8].y * h)
                x_m, y_m = int(hand_lms.landmark[12].x * w), int(hand_lms.landmark[12].y * h)
                
                d_ti = math.hypot(x_i - x_t, y_i - y_t)
                d_tm = math.hypot(x_m - x_t, y_m - y_t)
                
                # Determine pinch choice
                PINCH_THRESHOLD = 40
                selected_mode = None
                
                if d_ti < PINCH_THRESHOLD and d_tm >= PINCH_THRESHOLD:
                    selected_mode = "VOL"
                    cv2.line(img, (x_t, y_t), (x_i, y_i), COLOR_WARN, 3)
                elif d_tm < PINCH_THRESHOLD and d_ti >= PINCH_THRESHOLD:
                    selected_mode = "CALCI"
                    cv2.line(img, (x_t, y_t), (x_m, y_m), COLOR_ACCENT, 3)
                
                if selected_mode:
                    if timer_start == 0: timer_start = time.time()
                    elapsed = time.time() - timer_start
                    
                    draw_progress_arc(img, (x_t, y_t - 50), 20, min(1.0, elapsed/3.0), COLOR_PRIMARY, 4)
                    
                    if elapsed >= 3.0:
                        if selected_mode == "VOL":
                            state = STATE_VOLUME
                        elif selected_mode == "CALCI":
                            state = STATE_IDLE
                        timer_start = 0
                        is_waiting_for_hands_to_clear = True
                else:
                    timer_start = 0
            else:
                timer_start = 0

        # STATE: Idle - Waiting for the user to make an operation gesture
        elif state == STATE_IDLE:
            # Handle starting a calculation if an operation gesture is detected
            if detected_op:
                current_op = detected_op
                if history_val != 0:
                    # If we chained a result, skip asking for Num1 and go to Num2
                    val1 = history_val
                    state, is_waiting_for_hands_to_clear = STATE_NUM2, True
                else:
                    state, is_waiting_for_hands_to_clear = STATE_NUM1, True
            
            # Update UI text for Idle State
            if history_val != 0:
                status_msg = f"Mem: {history_val} | Select Op"
                instruction_msg = "+ (Thumb) | - (Index) | * (I+M) | / (Pinky)"
                
                # To clear history, show empty hands for 2 seconds
                if hands_are_clear:
                    if timer_start == 0: timer_start = time.time()
                    elapsed = time.time() - timer_start
                    draw_progress_arc(img, (260, 60), 20, min(1.0, elapsed/2.0), COLOR_WARN, 3)
                    if elapsed >= 2.0: 
                        history_val, timer_start = 0, 0 # History wiped
                else: 
                    timer_start = 0
            else:
                status_msg = "Awaiting Operation"
                instruction_msg = "+ (Thumb) | - (Index) | * (I+M) | / (Pinky)"

        # STATE: Num1 - Waiting for the first digit
        elif state == STATE_NUM1:
            status_msg = f"Operation: {current_op}"
            
            if is_waiting_for_hands_to_clear:
                instruction_msg = "Clear hands completely to start."
                if hands_are_clear: is_waiting_for_hands_to_clear = False
            else:
                instruction_msg = f"Show 1st Val ({current_combined_value}) & Hold"
                if current_combined_value > 0:
                    # Reset timer if they change the number they're holding
                    if current_combined_value != last_detected_value: timer_start = time.time()
                    elapsed = time.time() - timer_start
                    
                    # Target progress indicator
                    draw_progress_arc(img, (180, 60), 20, min(1.0, elapsed/target_hold_time), COLOR_ACCENT, 4)
                    
                    if elapsed >= target_hold_time:
                        val1 = current_combined_value
                        state, timer_start, is_waiting_for_hands_to_clear = STATE_NUM2, 0, True
                else: 
                    timer_start = 0
            last_detected_value = current_combined_value

        # STATE: Num2 - Waiting for the second digit
        elif state == STATE_NUM2:
            status_msg = f"{val1} {current_op} ?"
            
            if is_waiting_for_hands_to_clear:
                instruction_msg = "Clear hands completely to start."
                if hands_are_clear: is_waiting_for_hands_to_clear = False
            else:
                instruction_msg = f"Show 2nd Val ({current_combined_value}) & Hold"
                if current_combined_value > 0:
                    if current_combined_value != last_detected_value: timer_start = time.time()
                    elapsed = time.time() - timer_start
                    
                    draw_progress_arc(img, (260, 60), 20, min(1.0, elapsed/target_hold_time), COLOR_ACCENT, 4)
                    
                    if elapsed >= target_hold_time:
                        val2 = current_combined_value
                        state, timer_start, is_waiting_for_hands_to_clear = STATE_RESULT, 0, True
                else: 
                    timer_start = 0
            last_detected_value = current_combined_value

        # STATE: Result - Showing the calculation result
        elif state == STATE_RESULT:
            # Perform calculation
            res = 0
            if current_op == "+": res = val1 + val2
            elif current_op == "-": res = val1 - val2
            elif current_op == "*": res = val1 * val2
            elif current_op == "/": res = round(val1 / val2, 1) if val2 != 0 else "Error"
            
            status_msg = f"{val1} {current_op} {val2} = {res}"
            instruction_msg = "Fist (Reset) | Thumb (Carry Answer)"
            
            # Result Choice 1: Reset Flow (Show empty hands / Fist)
            if hands_are_clear:
                if timer_start == 0: timer_start = time.time()
                elapsed = time.time() - timer_start
                
                draw_transparent_rect(img, w//2 - 100, h//2 - 50, w//2 + 100, h//2 + 50, COLOR_BG, 0.8)
                cv2.putText(img, "Resetting...", (w//2 - 70, h//2 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_WARN, 2, cv2.LINE_AA)
                draw_progress_arc(img, (w//2, h//2 - 20), 15, min(1.0, elapsed/2.0), COLOR_WARN, 3)
                
                if elapsed >= 2.0:
                    val1 = val2 = history_val = 0
                    state, current_op, timer_start = STATE_IDLE, None, 0
                    
            # Result Choice 2: Continue Flow (Show Plus/Thumb gesture to carry answer)
            elif detected_op == "+":
                if timer_start == 0: timer_start = time.time()
                elapsed = time.time() - timer_start
                
                draw_transparent_rect(img, w//2 - 150, h//2 - 50, w//2 + 150, h//2 + 50, COLOR_BG, 0.8)
                cv2.putText(img, f"Carrying {res}...", (w//2 - 90, h//2 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_ACCENT, 2, cv2.LINE_AA)
                draw_progress_arc(img, (w//2, h//2 - 20), 15, min(1.0, elapsed/2.0), COLOR_ACCENT, 3)
                
                if elapsed >= 2.0:
                    history_val = res if res != "Error" else 0
                    val1 = val2 = 0
                    state, current_op, timer_start = STATE_IDLE, None, 0
            else: 
                timer_start = 0

        # STATE: Volume - Adjusting system volume
        elif state == STATE_VOLUME:
            status_msg = "Volume Control"
            instruction_msg = "Pinch to adjust. Close hand to exit."
            
            if results.multi_hand_landmarks:
                hand_lms = results.multi_hand_landmarks[0]
                
                x1, y1 = int(hand_lms.landmark[4].x * w), int(hand_lms.landmark[4].y * h)
                x2, y2 = int(hand_lms.landmark[8].x * w), int(hand_lms.landmark[8].y * h)
                
                cv2.line(img, (x1, y1), (x2, y2), COLOR_ACCENT, 3)
                cv2.circle(img, (x1, y1), 8, COLOR_WARN, cv2.FILLED)
                cv2.circle(img, (x2, y2), 8, COLOR_WARN, cv2.FILLED)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                cv2.circle(img, (cx, cy), 8, COLOR_ACCENT, cv2.FILLED)
                
                length = math.hypot(x2 - x1, y2 - y1)
                
                vol = np.interp(length, [30, 250], [minVol, maxVol])
                volBar = np.interp(length, [30, 250], [400, 150])
                volPer = np.interp(length, [30, 250], [0, 100])
                
                if audio_volume:
                    try:
                        audio_volume.SetMasterVolumeLevel(vol, None)
                    except Exception as e:
                        pass
                
                if length < 30:
                    cv2.circle(img, (cx, cy), 8, (0, 255, 0), cv2.FILLED)
                
                draw_transparent_rect(img, 50, 150, 85, 400, COLOR_BG, 0.7)
                cv2.rectangle(img, (50, int(volBar)), (85, 400), COLOR_ACCENT, cv2.FILLED)
                cv2.putText(img, f'{int(volPer)} %', (40, 430), cv2.FONT_HERSHEY_SIMPLEX, 1, COLOR_PRIMARY, 2, cv2.LINE_AA)
                
            if hands_are_clear:
                state = STATE_MENU
                timer_start = 0

        # --- Render the UI Text ---
        cv2.putText(img, status_msg, (40, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.2, COLOR_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(img, instruction_msg, (40, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_SECONDARY, 2, cv2.LINE_AA)

        cv2.imshow("Hand Calculator Elite Pro", img)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()