from collections import deque
from flask import Flask, render_template, Response, request, session, redirect, url_for, flash
import cv2
import numpy as np
import time

app = Flask(__name__)
app.secret_key = 'signspeak-secret-key-change-in-production'

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open camera")
else:
    print("Camera opened successfully")
letter = ""
detection_time = None
wave_buffer = deque(maxlen=15)
thumbs_up_buffer = deque(maxlen=15)
thumbs_down_buffer = deque(maxlen=15)
fist_buffer = deque(maxlen=15)
four_fingers_buffer = deque(maxlen=15)
prev_frame = None
wave_detected = False
thumbs_up_detected = False
thumbs_down_detected = False
fist_detected = False
four_fingers_detected = False
gesture_locked = False

def generate_frames():
    global letter, detection_time, prev_frame, wave_buffer, wave_detected, thumbs_up_buffer, thumbs_up_detected, thumbs_down_buffer, thumbs_down_detected, fist_buffer, fist_detected, four_fingers_buffer, four_fingers_detected, gesture_locked
    try:
        while True:
            success, frame = cap.read()
            if not success:
                print("Camera read failed, retrying...")
                cap.release()
                cap.open(0)
                continue

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Motion detection for all gestures
            if prev_frame is not None:
                diff = cv2.absdiff(prev_frame, gray)
                _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                # Find center of motion
                if contours:
                    largest_contour = max(contours, key=cv2.contourArea)
                    if cv2.contourArea(largest_contour) > 1000:
                        M = cv2.moments(largest_contour)
                        if M["m00"] != 0:
                            cx = int(M["m10"] / M["m00"])
                            cy = int(M["m01"] / M["m00"])
                            wave_buffer.append(cx / w)
                            
                            # Only track thumbs up/down if not in cooldown
                            if not thumbs_up_detected and not thumbs_down_detected:
                                thumbs_up_buffer.append(cy / h)
                                thumbs_down_buffer.append(cy / h)
                                # Track fist gesture (closed hand moving left to right)
                                if len(wave_buffer) > 0 and len(thumbs_up_buffer) > 0:
                                    x_movement = max(wave_buffer) - min(wave_buffer)
                                    y_movement = max(thumbs_up_buffer) - min(thumbs_up_buffer)
                                    # Detect closed fist moving left to right (horizontal movement with minimal vertical movement)
                                    if x_movement > 0.15 and y_movement < 0.05:  # Significant horizontal movement, minimal vertical movement
                                        fist_buffer.append(1)
                                    else:
                                        fist_buffer.append(0)
                                print(f"Wave buffer: {wave_buffer}, Thumbs up buffer: {thumbs_up_buffer}, Thumbs down buffer: {thumbs_down_buffer}, Fist buffer: {fist_buffer}")
            
            prev_frame = gray
            
            # Detect gestures with proper priority and logic
            if len(wave_buffer) == 15 and len(thumbs_up_buffer) == 15:
                x_positions = list(wave_buffer)
                max_x = max(x_positions)
                min_x = min(x_positions)
                x_range = max_x - min_x
                
                y_positions = list(thumbs_up_buffer)
                first_y = y_positions[0]
                last_y = y_positions[-1]
                y_diff = last_y - first_y
                
                # Check for fist gesture (closed hand)
                fist_count = sum(fist_buffer)
                fist_ratio = fist_count / len(fist_buffer) if len(fist_buffer) > 0 else 0
                
                print(f"Analysis: x_range={x_range:.3f}, y_diff={y_diff:.3f}, fist_ratio={fist_ratio:.2f}, wave_detected={wave_detected}, thumbs_up_detected={thumbs_up_detected}, thumbs_down_detected={thumbs_down_detected}, gesture_locked={gesture_locked}")
                
                # Only detect if not already locked
                if not gesture_locked:
                    print(f"Checking gestures: x_range={x_range:.3f}, abs(y_diff)={abs(y_diff):.3f}, y_diff={y_diff:.3f}, fist_ratio={fist_ratio:.2f}")
                    
                    # Priority 1: Fist gesture (closed hand) - highest priority
                    if fist_ratio > 0.3 and not fist_detected:  
                        letter = "a"
                        detection_time = time.time()
                        fist_detected = True
                        wave_detected = False
                        thumbs_up_detected = False
                        thumbs_down_detected = False
                        gesture_locked = True
                        print(f"Fist gesture detected! Showing a")
                    
                    # Priority 2: Thumbs up (upward movement) - check vertical first
                    elif y_diff < -0.05 and abs(y_diff) > abs(x_range) and not thumbs_up_detected:
                        letter = "well done my dear"
                        detection_time = time.time()
                        thumbs_up_detected = True
                        wave_detected = False
                        thumbs_down_detected = False
                        fist_detected = False
                        gesture_locked = True
                        print(f"Thumbs up gesture detected! Showing well done my dear")
                    
                    # Priority 3: Thumbs down (downward movement)
                    elif y_diff > 0.05 and abs(y_diff) > abs(x_range) and not thumbs_down_detected:
                        letter = "not bad"
                        detection_time = time.time()
                        thumbs_down_detected = True
                        wave_detected = False
                        thumbs_up_detected = False
                        fist_detected = False
                        gesture_locked = True
                        print(f"Thumbs down gesture detected! Showing not bad")
                    
                    # Priority 4: Four fingers gesture (stationary with slight movement)
                    elif x_range < 0.1 and abs(y_diff) < 0.1 and not four_fingers_detected:
                        letter = "b"
                        detection_time = time.time()
                        four_fingers_detected = True
                        wave_detected = False
                        thumbs_up_detected = False
                        thumbs_down_detected = False
                        fist_detected = False
                        gesture_locked = True
                        print(f"Four fingers gesture detected! Showing b")
                    
                    # Priority 5: Wave gesture (horizontal movement) - only if horizontal dominates
                    elif x_range > 0.15 and x_range > abs(y_diff) * 3 and not wave_detected:
                        letter = "hello"
                        detection_time = time.time()
                        wave_detected = True
                        thumbs_up_detected = False
                        thumbs_down_detected = False
                        fist_detected = False
                        four_fingers_detected = False
                        gesture_locked = True
                        print(f"Hi gesture detected! Showing hello")
                    
                    else:
                        print(f"No gesture detected - conditions not met")
                        # Reset flags if no gesture detected for a while (check even if gesture_locked)
                        if detection_time is not None and ((gesture_locked and time.time() - detection_time > 2) or (not gesture_locked and time.time() - detection_time > 10)):
                            print("Resetting gesture lock - no gesture detected")
                            gesture_locked = False
                            wave_detected = False
                            thumbs_up_detected = False
                            thumbs_down_detected = False
                            fist_detected = False
                            four_fingers_detected = False
                            detection_time = None
                            wave_buffer.clear()
                            thumbs_up_buffer.clear()
                            thumbs_down_buffer.clear()
                            fist_buffer.clear()
                            four_fingers_buffer.clear()
            
            # Clear text after 10 seconds
            if detection_time and time.time() - detection_time > 10:
                elapsed = time.time() - detection_time
                print(f"Clearing text after {elapsed:.2f} seconds")
                letter = ""
                detection_time = None
                wave_detected = False
                thumbs_up_detected = False
                thumbs_down_detected = False
                fist_detected = False
                four_fingers_detected = False
                gesture_locked = False
                wave_buffer.clear()
                thumbs_up_buffer.clear()
                thumbs_down_buffer.clear()
                fist_buffer.clear()
                four_fingers_buffer.clear()
                # Add cooldown period to prevent immediate re-detection
                time.sleep(1)
            
            # Display result
            if letter:
                cv2.putText(frame, letter, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
            
            ret, buffer = cv2.imencode('.jpg', frame)
            if not ret:
                continue
            frame = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    except Exception as e:
        print(f"Error in generate_frames: {e}")
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + b'\r\n')

@app.route('/')
def index():
    return redirect(url_for('login'))

@app.route('/home')
def home():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        if username == 'nagamjyothi691@gmail.com' and password == 'sign@2026':
            session['logged_in'] = True
            session['username'] = username
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password.', 'error')
    return render_template('login.html')

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

@app.route('/realtime')
def realtime():
    return render_template('realtime.html')

@app.route('/history')
def history():
    return render_template('history.html')

@app.route('/analytics')
def analytics():
    return render_template('analytics.html')

@app.route('/settings')
def settings():
    return render_template('settings.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/recognized')
def recognized():
    global letter, detection_time, wave_buffer, thumbs_up_buffer, thumbs_down_buffer, fist_buffer, four_fingers_buffer
    current_time = time.time()
    # Check if 10 seconds have passed and clear text
    if detection_time and current_time - detection_time > 10:
        letter = ""
        detection_time = None
        wave_buffer.clear()
        thumbs_up_buffer.clear()
        thumbs_down_buffer.clear()
        fist_buffer.clear()
        four_fingers_buffer.clear()
    return {'text': letter}

@app.route('/overlay')
def overlay():
    # Placeholder: could return hand landmark coordinates from MediaPipe
    return {'points': []}

@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True)