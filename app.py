from flask import Flask, render_template, redirect, url_for, Response, send_from_directory, send_file, request, flash
from flask_sqlalchemy import SQLAlchemy
from flask_wtf import FlaskForm
from wtforms import StringField, FileField
from wtforms.validators import DataRequired
import os
import io
import cv2
import face_recognition
import numpy as np
import pandas as pd
from threading import Thread, Lock
import time
from datetime import datetime

app = Flask(__name__)

# Initialize OpenCV face recognition
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
global users_data
users_data = {}  # Dictionary to store user data (name and image)

# Initialize CLAHE (Contrast Limited Adaptive Histogram Equalization) preprocessor
# Enhances facial contours and features in dimly lit classrooms or uneven lighting
clahe_processor = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

def apply_clahe(bgr_image):
    """Applies CLAHE on the Lightness (L) channel of LAB color space.
    Enhances local contrast in low-light and shadow areas without distorting skin tones.
    """
    if bgr_image is None or bgr_image.size == 0:
        return bgr_image
    try:
        lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        cl = clahe_processor.apply(l)
        return cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)
    except Exception as e:
        print(f"Error applying CLAHE: {e}")
        return bgr_image

# Configuration settings
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///students.db'
app.config['SECRET_KEY'] = "your_secret_key"
app.config['UPLOAD_FOLDER'] = 'media'  # Location for uploaded media files
app.config['ATTENDANCE_SCREENSHOTS_FOLDER'] = 'attendance_screenshots'  # Location for attendance screenshots
app.config['VISITOR_FOLDER'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Unrecognized', 'Visitor')  # Location for unrecognized visitor snapshots
app.config['ALLOWED_EXTENSIONS'] = {'jpg', 'jpeg', 'png', 'gif'}

# Create directories if they don't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['ATTENDANCE_SCREENSHOTS_FOLDER'], exist_ok=True)
os.makedirs(app.config['VISITOR_FOLDER'], exist_ok=True)

db = SQLAlchemy(app)

video_capture = None

# --- Threaded camera capture for smooth video ---
class CameraStream:
    """Threaded camera capture to prevent blocking the main thread."""
    def __init__(self, src=0):
        self.capture = cv2.VideoCapture(src)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.ret = False
        self.frame = None
        self.lock = Lock()
        self.stopped = False
        self.thread = Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while not self.stopped:
            ret, frame = self.capture.read()
            with self.lock:
                self.ret = ret
                self.frame = frame

    def read(self):
        with self.lock:
            return self.ret, self.frame.copy() if self.frame is not None else (False, None)

    def release(self):
        self.stopped = True
        self.thread.join(timeout=2)
        self.capture.release()

    def isOpened(self):
        return self.capture.isOpened()

camera_stream = None

# Define the Student database model
class Student(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    studentID = db.Column(db.String(10), unique=True, nullable=False)
    name = db.Column(db.String(100), nullable=False)
    roll_no = db.Column(db.String(20), nullable=False)
    class_name = db.Column(db.String(50), nullable=False)
    photo = db.Column(db.String(100), nullable=True)

# Define the Attendance database model
class Attendance(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    student_name = db.Column(db.String(100), nullable=False)
    student_id = db.Column(db.String(10), nullable=False)
    roll_no = db.Column(db.String(20), nullable=False)
    timestamp = db.Column(db.DateTime, nullable=False, default=datetime.now)
    date = db.Column(db.String(20), nullable=False)
    screenshot = db.Column(db.String(150), nullable=True)

# Define the form for adding a student
class StudentForm(FlaskForm):
    studentID = StringField('Student ID', validators=[DataRequired()])
    name = StringField('Name', validators=[DataRequired()])
    roll_no = StringField('Roll No', validators=[DataRequired()])
    class_name = StringField('Class', validators=[DataRequired()])
    photo = FileField('Photo')

with app.app_context():
    db.create_all()  # Create the database tables if they don't exist
    try:
        with db.engine.connect() as conn:
            cols = [row[1] for row in conn.execute(db.text("PRAGMA table_info(attendance)"))]
            if 'screenshot' not in cols:
                conn.execute(db.text("ALTER TABLE attendance ADD COLUMN screenshot VARCHAR(150)"))
                conn.commit()
    except Exception as e:
        print(f"Table verification note: {e}")

# Cooldown tracker: stores last attendance log time per student to avoid duplicates
attendance_cooldown = {}


def parse_student_info(name):
    """Safely parse student info from the filename/key.
    Expected format: name_rollno_studentid.jpg (stored as key without .jpg)
    Returns (display_name, roll_no, student_id) or fallback values.
    """
    if not name:
        return ("Unknown", "", "")
    # Remove file extension if present
    clean = name.rsplit('.', 1)[0] if '.' in name else name
    parts = clean.split('_')
    display_name = parts[0] if len(parts) >= 1 else "Unknown"
    roll_no = parts[1] if len(parts) >= 2 else ""
    student_id = parts[2] if len(parts) >= 3 else ""
    return (display_name, roll_no, student_id)


@app.route('/add_student', methods=['GET', 'POST'])
def add_student():
    form = StudentForm()
    if form.validate_on_submit():
        student = Student(
            studentID=form.studentID.data,
            name=form.name.data,
            roll_no=form.roll_no.data,
            class_name=form.class_name.data
        )

        # Handle photo upload
        file = form.photo.data
        if file and allowed_file(file.filename):
            # Construct a unique filename based on student's name, roll number, and studentID
            filename = f"{form.name.data}_{form.roll_no.data}_{form.studentID.data}.jpg"
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)
            student.photo = filename  # Store the filename in the database

            # Extract face encoding from the uploaded image and add it to users_data
            image = face_recognition.load_image_file(file_path)
            face_encodings_list = face_recognition.face_encodings(image)
            if len(face_encodings_list) == 0:
                # Try with CLAHE enhancement in case photo was taken in dim lighting
                enhanced_bgr = apply_clahe(cv2.imread(file_path))
                enhanced_rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
                face_encodings_list = face_recognition.face_encodings(enhanced_rgb)

            if len(face_encodings_list) > 0:
                users_data[filename] = face_encodings_list[0].tolist()
                db.session.add(student)
                db.session.commit()
                return redirect(url_for('students'))
            else:
                # No face detected in the uploaded photo — clean up and warn
                os.remove(file_path)
                flash("No face detected in the uploaded photo. Please upload a clear photo with a visible face.", "error")
        else:
            flash("Please upload a valid image file (jpg, jpeg, png, gif).", "error")

    return render_template('add_student.html', form=form)


def save_attendance_screenshot(frame, display_name, roll_no, student_id, timestamp_dt, face_box=None):
    """Takes a screenshot of the video frame, annotates it with student details and timestamp,
    and saves it to the attendance_screenshots folder. Returns the saved filename.
    """
    try:
        annotated = frame.copy()
        h, w, _ = annotated.shape

        # Draw green bounding box around face if coordinates are provided
        if face_box:
            x, y, bw, bh = face_box
            cv2.rectangle(annotated, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
            cv2.putText(annotated, f"Verified: {display_name}", (x, max(y - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

        # Draw dark translucent banner at the bottom for crisp readability
        banner_h = 70
        overlay = annotated.copy()
        cv2.rectangle(overlay, (0, h - banner_h), (w, h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.75, annotated, 0.25, 0, annotated)

        # Format details and timestamp
        date_str = timestamp_dt.strftime("%Y-%m-%d")
        time_str = timestamp_dt.strftime("%I:%M:%S %p")
        id_part = f"ID: {student_id}" if student_id else ""
        roll_part = f"Roll: {roll_no}" if roll_no else ""
        info_line = f"Student: {display_name}"
        if roll_part:
            info_line += f"  |  {roll_part}"
        if id_part:
            info_line += f"  |  {id_part}"

        status_line = f"Status: ATTENDANCE RECORDED  |  Date: {date_str}  |  Time: {time_str}"

        cv2.putText(annotated, info_line, (15, h - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(annotated, status_line, (15, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 128), 2)

        # Generate safe filename for Windows
        clean_name = "".join(c for c in display_name if c.isalnum() or c in ('_', '-')) or "student"
        clean_id = "".join(c for c in student_id if c.isalnum() or c in ('_', '-')) if student_id else "id"
        time_str_file = timestamp_dt.strftime("%Y%m%d_%H%M%S")
        filename = f"{clean_name}_{clean_id}_{time_str_file}.jpg"
        save_path = os.path.join(app.config['ATTENDANCE_SCREENSHOTS_FOLDER'], filename)

        cv2.imwrite(save_path, annotated)
        print(f"[Attendance] Screenshot saved to: {save_path}")
        return filename
    except Exception as e:
        print(f"Error saving attendance screenshot: {e}")
        return None


def save_unknown_visitor_snapshot(frame, face_box, duration):
    """Saves a timestamped snapshot of an unrecognized face/intruder present for >5 seconds
    into the 'Unrecognized/Visitor' admin folder.
    """
    try:
        now = datetime.now()
        annotated = frame.copy()
        h, w, _ = annotated.shape

        x, y, bw, bh = face_box
        # Draw bold red bounding box around the unknown face
        cv2.rectangle(annotated, (x, y), (x + bw, y + bh), (0, 0, 255), 3)
        cv2.putText(annotated, "UNRECOGNIZED / INTRUDER", (x, max(y - 12, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # Draw dark red/black banner at the bottom for prominent details
        banner_h = 75
        overlay = annotated.copy()
        cv2.rectangle(overlay, (0, h - banner_h), (w, h), (15, 15, 45), -1)
        cv2.addWeighted(overlay, 0.75, annotated, 0.25, 0, annotated)

        date_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%I:%M:%S %p")

        cv2.putText(annotated, "WARNING: UNRECOGNIZED VISITOR / INTRUDER DETECTED",
                    (15, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        cv2.putText(annotated, f"Date: {date_str}  |  Time: {time_str}  |  Visible: {duration:.1f}s (Not in database)",
                    (15, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)

        filename = f"visitor_{now.strftime('%Y%m%d_%H%M%S')}.jpg"
        save_path = os.path.join(app.config['VISITOR_FOLDER'], filename)
        cv2.imwrite(save_path, annotated)
        print(f"[SECURITY ALERT] Unrecognized visitor snapshot saved to: {save_path}")
        return filename
    except Exception as e:
        print(f"Error saving unknown visitor snapshot: {e}")
        return None


def log_attendance(stored_name, frame=None, face_box=None):
    """Log attendance for a recognized student.
    Uses the Attendance database table as the single source of truth.
    When a student is captured for attendance, takes a screenshot with details
    and timestamp, and saves it in attendance_screenshots folder.
    Returns (is_reentry, original_time_str):
      - is_reentry=False, original_time_str=current time  → first time today (or re-opened after deletion)
      - is_reentry=True,  original_time_str=first attendance time → already logged earlier today
    """
    now = datetime.now()
    today = now.strftime("%Y-%m-%d")
    display_name, roll_no, student_id = parse_student_info(stored_name)

    try:
        with app.app_context():
            # Check the Attendance database for this student today
            query = Attendance.query.filter_by(date=today)
            existing = None
            if student_id:
                existing = query.filter_by(student_id=student_id).order_by(Attendance.timestamp.asc()).first()
            if not existing and roll_no:
                existing = query.filter_by(roll_no=roll_no).order_by(Attendance.timestamp.asc()).first()
            if not existing and display_name:
                existing = query.filter_by(student_name=display_name).order_by(Attendance.timestamp.asc()).first()

            if existing:
                # Student already has attendance in the database today
                elapsed = (now - existing.timestamp).total_seconds()
                orig_time_str = existing.timestamp.strftime("%I:%M:%S %p")
                attendance_cooldown[stored_name] = existing.timestamp

                if elapsed > 10:
                    # Captured earlier today -> this is a re-entry
                    return (True, orig_time_str)
                else:
                    # Just marked within the last 10 seconds -> keep showing marked
                    return (False, orig_time_str)
            else:
                # No attendance found in database today (either new day or user deleted attendance!)
                attendance_cooldown.pop(stored_name, None)

                # Capture and save screenshot with details and timestamp
                screenshot_filename = None
                if frame is not None:
                    screenshot_filename = save_attendance_screenshot(
                        frame, display_name, roll_no, student_id, now, face_box
                    )

                attendance = Attendance(
                    student_name=display_name,
                    student_id=student_id,
                    roll_no=roll_no,
                    timestamp=now,
                    date=today,
                    screenshot=screenshot_filename
                )
                db.session.add(attendance)
                db.session.commit()
                attendance_cooldown[stored_name] = now
                return (False, now.strftime("%I:%M:%S %p"))
    except Exception as e:
        print(f"Error logging attendance: {e}")
        return (False, now.strftime("%I:%M:%S %p"))


def detect_faces():
    global camera_stream

    if camera_stream is None:
        camera_stream = CameraStream(0)

    frame_count = 0
    process_every_n = 3  # Run face recognition every N frames
    cached_results = []  # Cache: list of (x, y, w, h, name_info, timestamp, is_reentry, original_time, duration, is_intruder_logged, confidence_pct)
    unknown_face_trackers = []  # Track unknown faces: [{'encoding', 'first_seen', 'last_seen', 'logged', 'box'}]
    student_match_counts = {}  # Multi-frame verification count per candidate
    RECOGNITION_THRESHOLD = 0.48  # Strict threshold: authentic faces <= 0.42; unknown strangers >= 0.65+

    while True:
        if camera_stream is None:
            break

        ret, frame = camera_stream.read()
        if not ret or frame is None:
            time.sleep(0.01)
            continue

        frame_count += 1
        current_time = time.time()

        # Only run expensive face recognition every N frames
        if frame_count % process_every_n == 0:
            h_frame, w_frame = frame.shape[:2]
            gray_mean = np.mean(frame)

            # Resize frame to 1/4 size for fast face detection
            small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)

            # In dimly lit classrooms (mean brightness < 80), enhance small frame with CLAHE for detection
            if gray_mean < 80:
                clahe_small = apply_clahe(small_frame)
                rgb_small = cv2.cvtColor(clahe_small, cv2.COLOR_BGR2RGB)
            else:
                rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

            # Detect face locations on small frame
            face_locations = face_recognition.face_locations(rgb_small, model="hog")
            if not face_locations:
                # Fast fallback with upsampling for occluded or dim faces
                face_locations = face_recognition.face_locations(rgb_small, number_of_times_to_upsample=2, model="hog")

            # Scale face bounding boxes back to full-resolution frame coordinates
            scaled_locations = []
            for (top, right, bottom, left) in face_locations:
                scaled_locations.append((
                    max(0, top * 4),
                    min(w_frame, right * 4),
                    min(h_frame, bottom * 4),
                    max(0, left * 4)
                ))

            # Extract high-fidelity 128D encodings from the FULL RESOLUTION frame
            if scaled_locations:
                if gray_mean < 80:
                    rgb_full = cv2.cvtColor(apply_clahe(frame), cv2.COLOR_BGR2RGB)
                else:
                    rgb_full = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                face_encodings_list = face_recognition.face_encodings(rgb_full, scaled_locations)
            else:
                face_encodings_list = []

            cached_results = []
            current_seen_candidates = set()

            for (top, right, bottom, left), face_enc in zip(scaled_locations, face_encodings_list):
                name_info = None
                matched_filename = None
                best_distance = 1.0
                best_candidate_name = None
                confidence_pct = 0

                for stored_name, known_encoding in users_data.items():
                    dist = float(face_recognition.face_distance([known_encoding], face_enc)[0])
                    if dist < best_distance:
                        best_distance = dist
                        best_candidate_name = stored_name

                # Strict threshold check: distance must be strictly below 0.48
                if best_distance < RECOGNITION_THRESHOLD:
                    # Multi-frame verification: instant match if very confident (< 0.40),
                    # or 2 consecutive frames if borderline (0.40 - 0.48)
                    match_count = student_match_counts.get(best_candidate_name, 0) + 1
                    student_match_counts[best_candidate_name] = match_count
                    current_seen_candidates.add(best_candidate_name)

                    if best_distance < 0.40 or match_count >= 2:
                        name_info = parse_student_info(best_candidate_name)
                        matched_filename = best_candidate_name
                        confidence_pct = max(0, min(100, int((1.0 - (best_distance / RECOGNITION_THRESHOLD)) * 100)))
                        print(f"[RECOGNIZED] Student: {name_info[0]} | Dist: {best_distance:.4f} (Threshold: {RECOGNITION_THRESHOLD}) | Conf: {confidence_pct}%")
                    else:
                        print(f"[VERIFYING] Candidate: {best_candidate_name} | Dist: {best_distance:.4f} | Frame: {match_count}/2")
                else:
                    cand_label = best_candidate_name if best_candidate_name else "None"
                    print(f"[UNKNOWN FACE] Candidate: {cand_label} | Dist: {best_distance:.4f} (Threshold: {RECOGNITION_THRESHOLD}) -> REJECTED (Unknown)")

                # Record timestamp & face box for UI annotations
                timestamp = datetime.now().strftime("%I:%M:%S %p")
                face_box = (left, top, right - left, bottom - top)

                is_reentry = False
                original_time = timestamp
                duration = 0.0
                is_intruder_logged = False

                if matched_filename:
                    # Recognized student: auto-log attendance, take screenshot, check re-entry
                    is_reentry, original_time = log_attendance(matched_filename, frame=frame, face_box=face_box)
                else:
                    # Unknown face / Intruder: track continuous presence
                    matched_tracker = None
                    if unknown_face_trackers:
                        known_unknown_encs = [t['encoding'] for t in unknown_face_trackers]
                        distances = face_recognition.face_distance(known_unknown_encs, face_enc)
                        min_idx = int(np.argmin(distances))
                        if distances[min_idx] < 0.55:
                            matched_tracker = unknown_face_trackers[min_idx]

                    if matched_tracker:
                        matched_tracker['last_seen'] = current_time
                        matched_tracker['box'] = face_box
                    else:
                        matched_tracker = {
                            'encoding': face_enc,
                            'first_seen': current_time,
                            'last_seen': current_time,
                            'logged': False,
                            'box': face_box
                        }
                        unknown_face_trackers.append(matched_tracker)

                    duration = current_time - matched_tracker['first_seen']
                    is_intruder_logged = matched_tracker['logged']

                    # If unknown face sits in front of camera for more than 5 seconds, save snapshot
                    if duration >= 5.0 and not is_intruder_logged:
                        matched_tracker['logged'] = True
                        is_intruder_logged = True
                        save_unknown_visitor_snapshot(frame, face_box, duration)

                cached_results.append((left, top, right - left, bottom - top, name_info, timestamp, is_reentry, original_time, duration, is_intruder_logged, confidence_pct))

            # Prune student match counts for candidates not seen this cycle
            for cand in list(student_match_counts.keys()):
                if cand not in current_seen_candidates:
                    student_match_counts[cand] = max(0, student_match_counts[cand] - 1)
                    if student_match_counts[cand] == 0:
                        del student_match_counts[cand]

            # Prune unknown trackers not seen in the last 2.5 seconds (left camera view)
            unknown_face_trackers = [t for t in unknown_face_trackers if current_time - t['last_seen'] <= 2.5]

        # In dimly lit surroundings (mean brightness < 80), boost frame display with CLAHE
        gray_mean = np.mean(frame)
        if gray_mean < 80:
            frame_enhanced = apply_clahe(frame)
            frame = cv2.addWeighted(frame_enhanced, 0.70, frame, 0.30, 0)
            cv2.putText(frame, "LOW-LIGHT BOOST", (frame.shape[1] - 160, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

        # CLAHE status HUD indicator
        cv2.putText(frame, "CLAHE Low-Light: Active", (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 128), 1)

        # Draw cached results on the current frame
        for (x, y, w, h, name_info, timestamp, is_reentry, original_time, duration, is_intruder_logged, confidence_pct) in cached_results:
            if name_info:
                display_name, roll_no, student_id = name_info
                conf_str = f" ({confidence_pct}%)" if confidence_pct > 0 else ""

                if is_reentry:
                    color = (0, 255, 255)  # Yellow in BGR
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    lines = [
                        f"Name: {display_name}{conf_str}",
                        f"Roll No.: {roll_no}" if roll_no else "",
                        f"Student ID: {student_id}" if student_id else "",
                        "RE-ENTRY",
                        f"Attendance at: {original_time}"
                    ]
                    lines = [l for l in lines if l]
                    start_y = y - (len(lines) * 20) if y >= 100 else y + h + 20
                    for i, line in enumerate(lines):
                        line_color = (0, 165, 255) if line == "RE-ENTRY" else color
                        cv2.putText(frame, line, (x, start_y + (i * 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, line_color, 2)
                else:
                    color = (0, 255, 0)  # Green in BGR
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    lines = [
                        f"Name: {display_name}{conf_str}",
                        f"Roll No.: {roll_no}" if roll_no else "",
                        f"Student ID: {student_id}" if student_id else "",
                        f"Attendance Marked: {timestamp}"
                    ]
                    lines = [l for l in lines if l]
                    start_y = y - (len(lines) * 20) if y >= 80 else y + h + 20
                    for i, line in enumerate(lines):
                        cv2.putText(frame, line, (x, start_y + (i * 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            else:
                # Unknown / Intruder face
                if is_intruder_logged or duration >= 5.0:
                    # Red box: logged as intruder!
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 3)
                    lines = [
                        "UNKNOWN / INTRUDER",
                        "LOGGED (5s+)",
                        "Saved: Unrecognized/Visitor"
                    ]
                    start_y = y - (len(lines) * 20) if y >= 70 else y + h + 20
                    for i, line in enumerate(lines):
                        cv2.putText(frame, line, (x, start_y + (i * 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                else:
                    # Orange tracking box with live countdown
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 140, 255), 2)
                    countdown = max(0.0, 5.0 - duration)
                    lines = [
                        "Unknown Face",
                        f"Intruder check: {countdown:.1f}s"
                    ]
                    start_y = y - (len(lines) * 20) if y >= 50 else y + h + 20
                    for i, line in enumerate(lines):
                        cv2.putText(frame, line, (x, start_y + (i * 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 2)

        # Encode and yield the video frame
        ret, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ret:
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')


@app.route('/video_feed')
def video_feed():
    return Response(detect_faces(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/delete_student/<int:id>', methods=['POST'])
def delete_student(id):
    student = Student.query.get(id)
    if student:
        # Delete attendance records for this student
        if student.studentID:
            Attendance.query.filter_by(student_id=student.studentID).delete()
        if student.name:
            Attendance.query.filter_by(student_name=student.name).delete()

        # Remove from users_data
        if student.photo in users_data:
            del users_data[student.photo]
        for k in list(users_data.keys()):
            if student.photo and k == student.photo:
                del users_data[k]

        # Clear student from attendance_cooldown
        for k in list(attendance_cooldown.keys()):
            if (student.studentID and student.studentID in k) or (student.name and student.name in k) or (student.photo and student.photo in k):
                del attendance_cooldown[k]

        # Check if the student has a photo and delete it from the media folder
        if student.photo:
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], student.photo)
            if os.path.exists(file_path):
                os.remove(file_path)

        db.session.delete(student)
        db.session.commit()
    return redirect(url_for('students'))

@app.route('/')
def home():
    global camera_stream

    if camera_stream is not None:
        camera_stream.release()
        camera_stream = None

    total_students = Student.query.count()
    today_str = datetime.now().strftime("%Y-%m-%d")
    today_attendance = Attendance.query.filter_by(date=today_str).count()

    total_visitors = 0
    if os.path.exists(app.config['VISITOR_FOLDER']):
        total_visitors = len([f for f in os.listdir(app.config['VISITOR_FOLDER']) if allowed_file(f)])

    return render_template('home.html',
                           total_students=total_students,
                           today_attendance=today_attendance,
                           total_visitors=total_visitors,
                           today_str=today_str)

@app.route('/students')
def students():
    students = Student.query.all()
    return render_template('students.html', students=students)

@app.route('/live')
def live():
    return render_template('video_feed_live.html')

@app.route('/attendance')
def attendance():
    # Get optional date filter from query params
    date_filter = request.args.get('date', '')
    if date_filter:
        records = Attendance.query.filter_by(date=date_filter).order_by(Attendance.timestamp.desc()).all()
    else:
        records = Attendance.query.order_by(Attendance.timestamp.desc()).all()
    return render_template('attendance.html', records=records, date_filter=date_filter)

@app.route('/download_attendance_excel')
def download_attendance_excel():
    """Exports attendance records to an Excel (.xlsx) file with student name and all details."""
    date_filter = request.args.get('date', '')
    if date_filter:
        records = Attendance.query.filter_by(date=date_filter).order_by(Attendance.timestamp.asc()).all()
        filename_prefix = f"attendance_{date_filter}"
    else:
        records = Attendance.query.order_by(Attendance.timestamp.asc()).all()
        filename_prefix = "attendance_all_records"

    if not records:
        flash("No attendance records available to download.", "warning")
        return redirect(url_for('attendance', date=date_filter))

    data = []
    for idx, rec in enumerate(records, start=1):
        data.append({
            'S.No': idx,
            'Student Name': rec.student_name,
            'Roll No': rec.roll_no,
            'Student ID': rec.student_id,
            'Date': rec.date,
            'Time': rec.timestamp.strftime('%I:%M:%S %p'),
            'Screenshot File': rec.screenshot if rec.screenshot else 'N/A'
        })

    df = pd.DataFrame(data)
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        sheet_name = f"Attendance_{date_filter}" if date_filter else "Attendance_All"
        df.to_excel(writer, index=False, sheet_name=sheet_name[:31])

    output.seek(0)
    return send_file(
        output,
        download_name=f"{filename_prefix}.xlsx",
        as_attachment=True,
        mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    )

@app.route('/delete_attendance/<int:id>', methods=['POST'])
def delete_attendance(id):
    record = Attendance.query.get(id)
    if record:
        # Delete associated screenshot file if exists
        if record.screenshot:
            shot_path = os.path.join(app.config['ATTENDANCE_SCREENSHOTS_FOLDER'], record.screenshot)
            if os.path.exists(shot_path):
                os.remove(shot_path)

        # Clear student from attendance_cooldown so they won't show re-entry
        for k in list(attendance_cooldown.keys()):
            if (record.student_id and record.student_id in k) or (record.student_name and record.student_name in k):
                del attendance_cooldown[k]
        db.session.delete(record)
        db.session.commit()
    return redirect(url_for('attendance'))

@app.route('/clear_attendance', methods=['POST'])
def clear_attendance():
    # Remove all screenshot files
    records = Attendance.query.all()
    for rec in records:
        if rec.screenshot:
            shot_path = os.path.join(app.config['ATTENDANCE_SCREENSHOTS_FOLDER'], rec.screenshot)
            if os.path.exists(shot_path):
                try:
                    os.remove(shot_path)
                except Exception:
                    pass

    Attendance.query.delete()
    db.session.commit()
    attendance_cooldown.clear()
    return redirect(url_for('attendance'))

@app.route('/attendance_screenshot/<filename>')
def attendance_screenshot(filename):
    return send_from_directory(app.config['ATTENDANCE_SCREENSHOTS_FOLDER'], filename)

@app.route('/media/<filename>')
def media(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/visitors')
def visitors():
    """Admin view for unrecognized visitor / intruder logs."""
    folder = app.config['VISITOR_FOLDER']
    files = []
    if os.path.exists(folder):
        for f in os.listdir(folder):
            if allowed_file(f):
                full_path = os.path.join(folder, f)
                mod_time = datetime.fromtimestamp(os.path.getmtime(full_path))
                files.append({
                    'filename': f,
                    'timestamp': mod_time.strftime('%Y-%m-%d %I:%M:%S %p'),
                    'size_kb': round(os.path.getsize(full_path) / 1024, 1)
                })
        # Sort newest first
        files.sort(key=lambda x: x['filename'], reverse=True)

    return render_template('visitors.html', visitors=files, folder_path=folder)

@app.route('/visitor_snapshot/<path:filename>')
def visitor_snapshot(filename):
    """Serves visitor snapshot images from Unrecognized/Visitor."""
    return send_from_directory(app.config['VISITOR_FOLDER'], filename)

@app.route('/delete_visitor_snapshot/<path:filename>', methods=['POST'])
def delete_visitor_snapshot(filename):
    """Deletes an individual visitor snapshot."""
    file_path = os.path.join(app.config['VISITOR_FOLDER'], filename)
    if os.path.exists(file_path):
        os.remove(file_path)
        flash(f"Deleted visitor snapshot: {filename}", "success")
    return redirect(url_for('visitors'))

@app.route('/clear_visitor_snapshots', methods=['POST'])
def clear_visitor_snapshots():
    """Clears all visitor snapshots from Unrecognized/Visitor."""
    folder = app.config['VISITOR_FOLDER']
    count = 0
    if os.path.exists(folder):
        for f in os.listdir(folder):
            if allowed_file(f):
                try:
                    os.remove(os.path.join(folder, f))
                    count += 1
                except Exception:
                    pass
    flash(f"Cleared {count} visitor / intruder snapshot(s).", "info")
    return redirect(url_for('visitors'))

@app.route('/upload_students_excel', methods=['GET', 'POST'])
def upload_students_excel():
    if request.method == 'POST':
        file = request.files.get('excel_file')
        if not file or file.filename == '':
            flash('Please select an Excel or CSV file to upload.', 'error')
            return redirect(url_for('upload_students_excel'))

        filename = file.filename.lower()
        if not (filename.endswith('.xlsx') or filename.endswith('.xls') or filename.endswith('.csv')):
            flash('Invalid file format. Please upload an .xlsx, .xls, or .csv file.', 'error')
            return redirect(url_for('upload_students_excel'))

        try:
            # Read file into pandas DataFrame
            if filename.endswith('.csv'):
                df = pd.read_csv(file)
            else:
                df = pd.read_excel(file, engine='openpyxl' if filename.endswith('.xlsx') else None)

            if df.empty:
                flash('The uploaded file contains no data rows.', 'error')
                return redirect(url_for('upload_students_excel'))

            # Map columns flexibly (case-insensitive, ignores spaces/underscores)
            col_map = {}
            for col in df.columns:
                clean_col = str(col).strip().lower().replace(' ', '_').replace('-', '_')
                col_map[clean_col] = col

            def find_col(candidates):
                for c in candidates:
                    if c in col_map:
                        return col_map[c]
                return None

            id_col = find_col(['studentid', 'student_id', 'id', 'student_code', 'adm_no', 'admission_no'])
            name_col = find_col(['name', 'student_name', 'full_name', 'fullname', 'student'])
            roll_col = find_col(['roll_no', 'rollno', 'roll', 'roll_number', 'roll_num'])
            class_col = find_col(['class', 'class_name', 'grade', 'standard', 'sec', 'section'])
            photo_col = find_col(['photo', 'image', 'picture', 'photo_filename', 'photo_name'])

            missing = []
            if not id_col: missing.append('StudentID')
            if not name_col: missing.append('Name')
            if not roll_col: missing.append('Roll No')
            if not class_col: missing.append('Class')

            if missing:
                flash(f"Missing required columns in Excel: {', '.join(missing)}. Please use the sample template.", "error")
                return redirect(url_for('upload_students_excel'))

            added_count = 0
            updated_count = 0
            skipped_count = 0
            errors = []

            for index, row in df.iterrows():
                row_num = index + 2
                student_id = str(row[id_col]).strip() if pd.notna(row[id_col]) else ""
                name = str(row[name_col]).strip() if pd.notna(row[name_col]) else ""
                roll_no = str(row[roll_col]).strip() if pd.notna(row[roll_col]) else ""
                class_name = str(row[class_col]).strip() if pd.notna(row[class_col]) else ""
                photo_name = str(row[photo_col]).strip() if photo_col and pd.notna(row[photo_col]) else ""

                # Format numeric values (e.g. 101.0 -> 101)
                if roll_no.endswith('.0'):
                    roll_no = roll_no[:-2]
                if student_id.endswith('.0'):
                    student_id = student_id[:-2]

                if not student_id or not name:
                    skipped_count += 1
                    errors.append(f"Row {row_num}: Skipped due to missing StudentID or Name.")
                    continue

                # Check if photo exists in media folder and compute face encoding
                actual_photo = None
                if photo_name and allowed_file(photo_name):
                    photo_path = os.path.join(app.config['UPLOAD_FOLDER'], photo_name)
                    if os.path.exists(photo_path):
                        actual_photo = photo_name
                        try:
                            img = face_recognition.load_image_file(photo_path)
                            encs = face_recognition.face_encodings(img)
                            if len(encs) > 0:
                                users_data[photo_name] = encs[0].tolist()
                        except Exception as e:
                            print(f"Error encoding photo {photo_name}: {e}")

                existing = Student.query.filter_by(studentID=student_id).first()
                if existing:
                    existing.name = name
                    existing.roll_no = roll_no
                    existing.class_name = class_name
                    if actual_photo:
                        existing.photo = actual_photo
                    updated_count += 1
                else:
                    new_student = Student(
                        studentID=student_id,
                        name=name,
                        roll_no=roll_no,
                        class_name=class_name,
                        photo=actual_photo
                    )
                    db.session.add(new_student)
                    added_count += 1

            db.session.commit()

            summary = f"Excel import completed! Added {added_count} student(s)"
            if updated_count > 0:
                summary += f", updated {updated_count} existing student(s)"
            if skipped_count > 0:
                summary += f", skipped {skipped_count} row(s)"
            flash(summary, "success")

            for err in errors[:5]:
                flash(err, "warning")

            return redirect(url_for('students'))

        except Exception as e:
            flash(f"Error parsing Excel file: {str(e)}", "error")
            return redirect(url_for('upload_students_excel'))

    return render_template('upload_students.html')


@app.route('/download_student_template')
def download_student_template():
    """Generates and downloads a sample Excel template for student bulk upload."""
    sample_data = [
        {
            'StudentID': 'STU001',
            'Name': 'Rahul Sharma',
            'Roll_No': '101',
            'Class': '10-A',
            'Photo': 'rahul_101_STU001.jpg (optional)'
        },
        {
            'StudentID': 'STU002',
            'Name': 'Priya Patel',
            'Roll_No': '102',
            'Class': '10-A',
            'Photo': ''
        },
        {
            'StudentID': 'STU003',
            'Name': 'Amit Kumar',
            'Roll_No': '103',
            'Class': '10-B',
            'Photo': ''
        }
    ]
    df = pd.DataFrame(sample_data)
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Students')
    output.seek(0)
    return send_file(
        output,
        download_name='students_template.xlsx',
        as_attachment=True,
        mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    )


@app.route('/upload_student_photo/<int:id>', methods=['POST'])
def upload_student_photo(id):
    """Allows uploading a photo for an existing student (e.g. after importing from Excel)."""
    student = Student.query.get(id)
    if not student:
        flash("Student not found.", "error")
        return redirect(url_for('students'))

    file = request.files.get('photo')
    if file and allowed_file(file.filename):
        filename = f"{student.name}_{student.roll_no}_{student.studentID}.jpg"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        image = face_recognition.load_image_file(file_path)
        face_encodings_list = face_recognition.face_encodings(image)
        if len(face_encodings_list) == 0:
            # Try with CLAHE enhancement for dimly lit photos
            enhanced_bgr = apply_clahe(cv2.imread(file_path))
            face_encodings_list = face_recognition.face_encodings(cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB))

        if len(face_encodings_list) > 0:
            users_data[filename] = face_encodings_list[0].tolist()
            student.photo = filename
            db.session.commit()
            flash(f"Photo uploaded and face enrolled for {student.name}!", "success")
        else:
            if os.path.exists(file_path):
                os.remove(file_path)
            flash("No face detected in the photo. Please upload a clear photo with a visible face.", "error")
    else:
        flash("Please upload a valid image file (.jpg, .jpeg, .png, .gif).", "error")

    return redirect(url_for('students'))


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


if __name__ == '__main__':
    # Load known user images from the 'media' folder and create face encodings
    for filename in os.listdir(app.config['UPLOAD_FOLDER']):
        if allowed_file(filename):
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            image = face_recognition.load_image_file(file_path)
            face_encodings_list = face_recognition.face_encodings(image)
            if len(face_encodings_list) == 0:
                enhanced_bgr = apply_clahe(cv2.imread(file_path))
                face_encodings_list = face_recognition.face_encodings(cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB))
            if len(face_encodings_list) > 0:
                users_data[filename] = face_encodings_list[0].tolist()
            else:
                print(f"Warning: No face found in {filename}, skipping.")
    app.run(debug=True, host='0.0.0.0', port=8000)