import cv2
import mediapipe as mp
import numpy as np
import pyttsx3
import threading
import queue
import time # Import time for potential future use (like feedback smoothing)

# Initialize MediaPipe components
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# --- Text-to-Speech (TTS) Setup ---

def speak_worker(engine, q):
    """A worker function to process feedback messages from the queue."""
    while True:
        try:
            message = q.get()
            if message is None:
                break
            engine.say(message)
            engine.runAndWait()
        finally:
            q.task_done()

# --- Angle Calculation ---

def calculate_angle(a, b, c):
    """Calculates the angle between three 3D points."""
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    ba = a - b
    bc = c - b
    dot_product = np.dot(ba, bc)
    magnitude_ba = np.linalg.norm(ba)
    magnitude_bc = np.linalg.norm(bc)
    if magnitude_ba == 0 or magnitude_bc == 0:
        return 180.0
    cosine_angle = dot_product / (magnitude_ba * magnitude_bc)
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
    angle_rad = np.arccos(cosine_angle)
    angle_deg = np.degrees(angle_rad)
    return angle_deg

# --- Function to get coordinates safely ---
def get_coords(landmarks, landmark_enum):
    """Safely gets landmark coordinates."""
    try:
        lm = landmarks[landmark_enum.value]
        # Check visibility before returning coordinates
        if lm.visibility < 0.3: # Threshold can be adjusted
             return None # Return None if landmark is not clearly visible
        return [lm.x, lm.y, lm.z]
    except IndexError:
        return None # Return None if landmark index is out of bounds


def main():
    # --- Initialize TTS Engine and Queue ---
    try:
        engine = pyttsx3.init()
    except Exception as e:
        print(f"Error initializing pyttsx3: {e}")
        engine = None

    feedback_queue = queue.Queue()
    if engine:
        threading.Thread(target=speak_worker, args=(engine, feedback_queue), daemon=True).start()

    def speak(text):
        if engine:
            feedback_queue.put(text)

    # --- Auto-detect webcam ---
    cap = None
    possible_indices = [0, 1, 2, -1]
    found_camera = False
    for index in possible_indices:
        # Try default API
        cap_test = cv2.VideoCapture(index)
        if cap_test.isOpened():
            cap = cap_test
            print(f"Successfully opened camera at index {index}.")
            found_camera = True
            break
        else:
            cap_test.release() # Release if not opened

        # Try DSHOW API
        cap_test = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap_test.isOpened():
            cap = cap_test
            print(f"Successfully opened camera at index {index} with DSHOW.")
            found_camera = True
            break
        else:
            cap_test.release()

    if not found_camera:
        print("Error: Could not open any video device.")
        # ... (rest of error message) ...
        return

    # --- Exercise Mode & Variables ---
    current_mode = 'bicep'
    left_counter, left_stage, feedback_left, last_feedback_left = 0, 'down', '', ''
    right_counter, right_stage, feedback_right, last_feedback_right = 0, 'down', '', ''
    squat_counter, squat_stage, squat_feedback, last_squat_feedback = 0, 'up', '', ''
    squat_depth_reached = False # New flag for squat depth
    sp_left_counter, sp_left_stage, sp_feedback_left, last_sp_feedback_left = 0, 'down', '', ''
    sp_right_counter, sp_right_stage, sp_feedback_right, last_sp_feedback_right = 0, 'down', '', ''
    pushup_counter, pushup_stage, pushup_feedback, last_pushup_feedback = 0, 'up', '', ''
    pushup_depth_reached = False # New flag for pushup depth

    speak("AI Coach activated. Bicep curl mode.")

    # MediaPipe Pose instance
    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("Ignoring empty camera frame.")
                continue

            # --- Pre-process ---
            frame = cv2.flip(frame, 1)
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            h, w, _ = image.shape # Get image dimensions for coordinate conversion

            # --- Detection ---
            results = pose.process(image)

            # --- Render & Logic ---
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            try:
                if results.pose_landmarks:
                    landmarks = results.pose_landmarks.landmark

                    # --- BICEP CURL LOGIC ---
                    if current_mode == 'bicep':
                        squat_feedback, sp_feedback_left, sp_feedback_right, pushup_feedback = '', '', '', ''
                        # Get coordinates safely
                        l_shoulder = get_coords(landmarks, mp_pose.PoseLandmark.LEFT_SHOULDER)
                        l_elbow = get_coords(landmarks, mp_pose.PoseLandmark.LEFT_ELBOW)
                        l_wrist = get_coords(landmarks, mp_pose.PoseLandmark.LEFT_WRIST)
                        l_hip = get_coords(landmarks, mp_pose.PoseLandmark.LEFT_HIP)
                        r_shoulder = get_coords(landmarks, mp_pose.PoseLandmark.RIGHT_SHOULDER)
                        r_elbow = get_coords(landmarks, mp_pose.PoseLandmark.RIGHT_ELBOW)
                        r_wrist = get_coords(landmarks, mp_pose.PoseLandmark.RIGHT_WRIST)
                        r_hip = get_coords(landmarks, mp_pose.PoseLandmark.RIGHT_HIP)

                        # --- LEFT ARM ---
                        if l_shoulder and l_elbow and l_wrist and l_hip:
                            left_curl_angle = calculate_angle(l_shoulder, l_elbow, l_wrist)
                            left_form_angle = calculate_angle(l_hip, l_shoulder, l_elbow)

                            # Visualize angle
                            cv2.putText(image, str(int(left_curl_angle)),
                                        tuple(np.multiply([l_elbow[0], l_elbow[1]], [w, h]).astype(int)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)

                            if left_form_angle > 45: feedback_left = "ELBOW SWING"
                            elif feedback_left == "ELBOW SWING": feedback_left, last_feedback_left = "", ""
                            if left_curl_angle < 70:
                                left_stage = "up"
                                if feedback_left == '': feedback_left = "LOWER FULLY"
                            if left_curl_angle > 160 and left_stage == 'up':
                                left_stage, left_counter = "down", left_counter + 1
                                feedback_left = "GOOD REP"
                                print(f"Left Rep Count: {left_counter}")
                                speak(f"Left {left_counter}")
                        else:
                             feedback_left = "LEFT ARM NOT VISIBLE"


                        # --- RIGHT ARM ---
                        if r_shoulder and r_elbow and r_wrist and r_hip:
                            right_curl_angle = calculate_angle(r_shoulder, r_elbow, r_wrist)
                            right_form_angle = calculate_angle(r_hip, r_shoulder, r_elbow)

                             # Visualize angle
                            cv2.putText(image, str(int(right_curl_angle)),
                                        tuple(np.multiply([r_elbow[0], r_elbow[1]], [w, h]).astype(int)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)

                            if right_form_angle > 45: feedback_right = "ELBOW SWING"
                            elif feedback_right == "ELBOW SWING": feedback_right, last_feedback_right = "", ""
                            if right_curl_angle < 70:
                                right_stage = "up"
                                if feedback_right == '': feedback_right = "LOWER FULLY"
                            if right_curl_angle > 160 and right_stage == 'up':
                                right_stage, right_counter = "down", right_counter + 1
                                feedback_right = "GOOD REP"
                                print(f"Right Rep Count: {right_counter}")
                                speak(f"Right {right_counter}")
                        else:
                            feedback_right = "RIGHT ARM NOT VISIBLE"

                        # --- Speak Bicep Feedback ---
                        if feedback_left and feedback_left != last_feedback_left: speak(f"Left arm: {feedback_left}"); last_feedback_left = feedback_left
                        if feedback_right and feedback_right != last_feedback_right: speak(f"Right arm: {feedback_right}"); last_feedback_right = feedback_right

                    # --- SQUAT LOGIC ---
                    elif current_mode == 'squat':
                        feedback_left, feedback_right, sp_feedback_left, sp_feedback_right, pushup_feedback = '', '', '', '', ''
                        # Get coords
                        l_shoulder = get_coords(landmarks, mp_pose.PoseLandmark.LEFT_SHOULDER)
                        l_hip = get_coords(landmarks, mp_pose.PoseLandmark.LEFT_HIP)
                        l_knee = get_coords(landmarks, mp_pose.PoseLandmark.LEFT_KNEE)
                        l_ankle = get_coords(landmarks, mp_pose.PoseLandmark.LEFT_ANKLE)

                        if l_hip and l_knee and l_ankle and l_shoulder:
                            knee_angle = calculate_angle(l_hip, l_knee, l_ankle)
                            back_angle = calculate_angle(l_shoulder, l_hip, l_knee) # Angle relevant for "chest up"

                            # Visualize angles
                            cv2.putText(image, str(int(knee_angle)),
                                        tuple(np.multiply([l_knee[0], l_knee[1]], [w, h]).astype(int)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
                            cv2.putText(image, str(int(back_angle)),
                                        tuple(np.multiply([l_hip[0], l_hip[1]], [w, h]).astype(int)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)


                            # --- FORM CHECK ---
                            current_feedback = "" # Use temporary feedback to avoid overlap
                            if back_angle < 80: current_feedback = "CHEST UP!"
                            # --- DEPTH & COUNTER LOGIC ---
                            if knee_angle < 100: # Adjusted depth threshold slightly
                                squat_stage = "down"
                                squat_depth_reached = True # Mark that depth was reached
                                if current_feedback == '': current_feedback = "STAND UP"
                            # Check if returning up
                            if knee_angle > 160 and squat_stage == 'down':
                                if squat_depth_reached:
                                    squat_stage, squat_counter = "up", squat_counter + 1
                                    current_feedback = "GOOD REP"
                                    print(f"Squat Rep Count: {squat_counter}")
                                    speak(str(squat_counter))
                                    squat_depth_reached = False # Reset depth flag for next rep
                                else:
                                     # If they didn't go deep enough before standing
                                    current_feedback = "GO DEEPER"
                                    squat_stage = "up" # Still reset stage
                                    squat_depth_reached = False

                            squat_feedback = current_feedback # Update main feedback var

                        else:
                            squat_feedback = "BODY NOT FULLY VISIBLE"


                        # --- Speak Squat Feedback ---
                        if squat_feedback and squat_feedback != last_squat_feedback: speak(squat_feedback); last_squat_feedback = squat_feedback

                    # --- SHOULDER PRESS LOGIC ---
                    elif current_mode == 'shoulder_press':
                        feedback_left, feedback_right, squat_feedback, pushup_feedback = '', '', '', ''
                        # Get coords
                        l_shoulder = get_coords(landmarks, mp_pose.PoseLandmark.LEFT_SHOULDER)
                        l_elbow = get_coords(landmarks, mp_pose.PoseLandmark.LEFT_ELBOW)
                        l_wrist = get_coords(landmarks, mp_pose.PoseLandmark.LEFT_WRIST)
                        r_shoulder = get_coords(landmarks, mp_pose.PoseLandmark.RIGHT_SHOULDER)
                        r_elbow = get_coords(landmarks, mp_pose.PoseLandmark.RIGHT_ELBOW)
                        r_wrist = get_coords(landmarks, mp_pose.PoseLandmark.RIGHT_WRIST)

                        # --- LEFT ARM ---
                        if l_shoulder and l_elbow and l_wrist:
                            left_press_angle = calculate_angle(l_shoulder, l_elbow, l_wrist)
                            # Visualize angle
                            cv2.putText(image, str(int(left_press_angle)),
                                        tuple(np.multiply([l_elbow[0], l_elbow[1]], [w, h]).astype(int)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)

                            if left_press_angle > 160: sp_left_stage, sp_feedback_left = "up", "LOWER FULLY"
                            if left_press_angle < 100 and sp_left_stage == 'up':
                                sp_left_stage, sp_left_counter = "down", sp_left_counter + 1
                                sp_feedback_left = "GOOD REP"
                                print(f"Left Press Count: {sp_left_counter}")
                                speak(f"Left {sp_left_counter}")
                            elif sp_left_stage == 'down' and left_press_angle < 100: sp_feedback_left = "PUSH HIGHER"
                        else:
                             sp_feedback_left = "LEFT ARM NOT VISIBLE"


                        # --- RIGHT ARM ---
                        if r_shoulder and r_elbow and r_wrist:
                            right_press_angle = calculate_angle(r_shoulder, r_elbow, r_wrist)
                             # Visualize angle
                            cv2.putText(image, str(int(right_press_angle)),
                                        tuple(np.multiply([r_elbow[0], r_elbow[1]], [w, h]).astype(int)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)

                            if right_press_angle > 160: sp_right_stage, sp_feedback_right = "up", "LOWER FULLY"
                            if right_press_angle < 100 and sp_right_stage == 'up':
                                sp_right_stage, sp_right_counter = "down", sp_right_counter + 1
                                sp_feedback_right = "GOOD REP"
                                print(f"Right Press Count: {sp_right_counter}")
                                speak(f"Right {sp_right_counter}")
                            elif sp_right_stage == 'down' and right_press_angle < 100: sp_feedback_right = "PUSH HIGHER"
                        else:
                            sp_feedback_right = "RIGHT ARM NOT VISIBLE"

                        # --- Speak Shoulder Press Feedback ---
                        if sp_feedback_left and sp_feedback_left != last_sp_feedback_left: speak(f"Left arm: {sp_feedback_left}"); last_sp_feedback_left = sp_feedback_left
                        if sp_feedback_right and sp_feedback_right != last_sp_feedback_right: speak(f"Right arm: {sp_feedback_right}"); last_sp_feedback_right = sp_feedback_right


                    # --- PUSH-UP LOGIC ---
                    elif current_mode == 'pushup':
                        feedback_left, feedback_right, squat_feedback, sp_feedback_left, sp_feedback_right = '', '', '', '', ''
                        # Get coords
                        l_shoulder = get_coords(landmarks, mp_pose.PoseLandmark.LEFT_SHOULDER)
                        l_elbow = get_coords(landmarks, mp_pose.PoseLandmark.LEFT_ELBOW)
                        l_wrist = get_coords(landmarks, mp_pose.PoseLandmark.LEFT_WRIST)
                        l_hip = get_coords(landmarks, mp_pose.PoseLandmark.LEFT_HIP)
                        l_ankle = get_coords(landmarks, mp_pose.PoseLandmark.LEFT_ANKLE) # Using ankle for back straightness

                        if l_shoulder and l_elbow and l_wrist and l_hip and l_ankle:
                            elbow_angle = calculate_angle(l_shoulder, l_elbow, l_wrist)
                            back_angle = calculate_angle(l_shoulder, l_hip, l_ankle) # More accurate back angle using ankle

                             # Visualize angles
                            cv2.putText(image, str(int(elbow_angle)),
                                        tuple(np.multiply([l_elbow[0], l_elbow[1]], [w, h]).astype(int)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
                            cv2.putText(image, str(int(back_angle)),
                                        tuple(np.multiply([l_hip[0], l_hip[1]], [w, h]).astype(int)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)

                            # --- FORM CHECK ---
                            current_feedback = ""
                            if back_angle < 165: current_feedback = "HIP SAG!" # Stricter angle
                            elif back_angle > 195: current_feedback = "HIP PIKE!" # Stricter angle

                            # --- DEPTH & COUNTER LOGIC ---
                            if elbow_angle < 120: # Adjusted depth threshold
                                pushup_stage = "down"
                                pushup_depth_reached = True
                                if current_feedback == '': current_feedback = "PUSH UP"
                            # Check if returning up
                            if elbow_angle > 150 and pushup_stage == 'down':
                                if pushup_depth_reached:
                                    pushup_stage, pushup_counter = "up", pushup_counter + 1
                                    current_feedback = "GOOD REP"
                                    print(f"Push-up Rep Count: {pushup_counter}")
                                    speak(str(pushup_counter))
                                    pushup_depth_reached = False
                                else:
                                    current_feedback = "GO DEEPER"
                                    pushup_stage = "up"
                                    pushup_depth_reached = False

                            pushup_feedback = current_feedback
                        else:
                            pushup_feedback = "BODY NOT FULLY VISIBLE"


                        # --- Speak Push-up Feedback ---
                        if pushup_feedback and pushup_feedback != last_pushup_feedback: speak(pushup_feedback); last_pushup_feedback = pushup_feedback

            except Exception as e:
                 print(f"Error processing landmarks or calculating angles: {e}") # Print specific error
                 # Optionally reset feedbacks or stages here if needed
                 feedback_left, feedback_right, squat_feedback, sp_feedback_left, sp_feedback_right, pushup_feedback = 'ERROR', 'ERROR', 'ERROR', 'ERROR', 'ERROR', 'ERROR'
                 # pass # Or keep passing silently

            # --- Render UI (remains largely the same, just displays the variables) ---
            if current_mode == 'bicep':
                cv2.rectangle(image, (0,0), (500, 130), (245,117,16), -1)
                cv2.putText(image, 'LEFT ARM', (15, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
                cv2.putText(image, 'REPS', (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
                cv2.putText(image, str(left_counter), (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 2, cv2.LINE_AA)
                cv2.putText(image, 'STAGE', (95, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
                cv2.putText(image, left_stage.upper(), (90, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 2, cv2.LINE_AA)
                cv2.putText(image, 'FEEDBACK', (15, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
                cv2.putText(image, feedback_left, (90, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
                cv2.putText(image, 'RIGHT ARM', (265, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
                cv2.putText(image, 'REPS', (265, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
                cv2.putText(image, str(right_counter), (260, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 2, cv2.LINE_AA)
                cv2.putText(image, 'STAGE', (345, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
                cv2.putText(image, right_stage.upper(), (340, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 2, cv2.LINE_AA)
                cv2.putText(image, 'FEEDBACK', (265, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
                cv2.putText(image, feedback_right, (340, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
            elif current_mode == 'squat':
                cv2.rectangle(image, (0,0), (250, 130), (245,117,16), -1)
                cv2.putText(image, 'SQUATS', (15, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
                cv2.putText(image, 'REPS', (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
                cv2.putText(image, str(squat_counter), (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 2, cv2.LINE_AA)
                cv2.putText(image, 'STAGE', (95, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
                cv2.putText(image, squat_stage.upper(), (90, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 2, cv2.LINE_AA)
                cv2.putText(image, 'FEEDBACK', (15, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
                cv2.putText(image, squat_feedback, (90, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
            elif current_mode == 'shoulder_press':
                 cv2.rectangle(image, (0,0), (500, 130), (245,117,16), -1)
                 cv2.putText(image, 'LEFT ARM (PRESS)', (15, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
                 cv2.putText(image, 'REPS', (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
                 cv2.putText(image, str(sp_left_counter), (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 2, cv2.LINE_AA)
                 cv2.putText(image, 'STAGE', (95, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
                 cv2.putText(image, sp_left_stage.upper(), (90, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 2, cv2.LINE_AA)
                 cv2.putText(image, 'FEEDBACK', (15, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
                 cv2.putText(image, sp_feedback_left, (90, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
                 cv2.putText(image, 'RIGHT ARM (PRESS)', (265, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
                 cv2.putText(image, 'REPS', (265, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
                 cv2.putText(image, str(sp_right_counter), (260, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 2, cv2.LINE_AA)
                 cv2.putText(image, 'STAGE', (345, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
                 cv2.putText(image, sp_right_stage.upper(), (340, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 2, cv2.LINE_AA)
                 cv2.putText(image, 'FEEDBACK', (265, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
                 cv2.putText(image, sp_feedback_right, (340, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
            elif current_mode == 'pushup':
                cv2.rectangle(image, (0,0), (250, 130), (245,117,16), -1)
                cv2.putText(image, 'PUSH-UPS', (15, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
                cv2.putText(image, 'REPS', (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
                cv2.putText(image, str(pushup_counter), (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 2, cv2.LINE_AA)
                cv2.putText(image, 'STAGE', (95, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
                cv2.putText(image, pushup_stage.upper(), (90, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 2, cv2.LINE_AA)
                cv2.putText(image, 'FEEDBACK', (15, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
                cv2.putText(image, pushup_feedback, (90, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)

            # --- Mode Instructions ---
            cv2.rectangle(image, (0, h - 40), (w, h), (255,255,255), -1)
            mode_text = f"MODE: {current_mode.upper()} (b: Bicep, s: Squat, p: Press, u: Pushup, r: Reset)"
            cv2.putText(image, mode_text, (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 1, cv2.LINE_AA)

            # Draw landmarks
            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=2),
                    mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2))

            # Display
            cv2.imshow('AI Fitness Coach', image)

            # --- Exit/Reset/Mode Logic ---
            key = cv2.waitKey(10)
            if key & 0xFF == ord('q'): speak("Workout complete. Goodbye."); break
            if key & 0xFF == ord('r'):
                print("--- RESETTING COUNTERS ---"); speak("Resetting counters.")
                left_counter, left_stage, last_feedback_left = 0, 'down', ''
                right_counter, right_stage, last_feedback_right = 0, 'down', ''
                squat_counter, squat_stage, last_squat_feedback = 0, 'up', ''
                squat_depth_reached = False
                sp_left_counter, sp_left_stage, last_sp_feedback_left = 0, 'down', ''
                sp_right_counter, sp_right_stage, last_sp_feedback_right = 0, 'down', ''
                pushup_counter, pushup_stage, last_pushup_feedback = 0, 'up', ''
                pushup_depth_reached = False

            if key & 0xFF == ord('b'): print("--- BICEP MODE ---"); speak("Bicep curl mode."); current_mode = 'bicep'
            if key & 0xFF == ord('s'): print("--- SQUAT MODE ---"); speak("Squat mode."); current_mode = 'squat'
            if key & 0xFF == ord('p'): print("--- PRESS MODE ---"); speak("Shoulder press mode."); current_mode = 'shoulder_press'
            if key & 0xFF == ord('u'): print("--- PUSHUP MODE ---"); speak("Push up mode."); current_mode = 'pushup'

    # Clean up
    if engine:
        feedback_queue.put(None)
        feedback_queue.join()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
