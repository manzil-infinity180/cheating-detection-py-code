from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import dlib
import base64
from datetime import datetime
import json
import os
from ultralytics import YOLO
import time

app = Flask(__name__)
CORS(app)

# Initialize models
print("Loading models...")
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("models/shape_predictor_68_face_landmarks.dat")
yolo_model = YOLO("models/best_yolov12.pt")  # or best_yolov8.pt
print("Models loaded successfully!")

# Storage for session data
sessions = {}
violation_logs = {}

# Configuration
HEAD_POSE_THRESHOLD = 20  # degrees
GAZE_THRESHOLD = 15  # degrees
MOBILE_CONFIDENCE_THRESHOLD = 0.5
VIOLATION_COOLDOWN = 3  # seconds between same type violations

class ProctoringMonitor:
    def __init__(self, meeting_id):
        self.meeting_id = meeting_id
        self.violations = []
        self.last_violation_time = {}
        self.frame_count = 0
        self.start_time = datetime.now()
        
    def add_violation(self, violation_type, message, severity="medium"):
        current_time = time.time()
        
        # Check cooldown to avoid spam
        if violation_type in self.last_violation_time:
            if current_time - self.last_violation_time[violation_type] < VIOLATION_COOLDOWN:
                return None
        
        violation = {
            "type": violation_type,
            "message": message,
            "severity": severity,
            "timestamp": datetime.now().isoformat(),
            "frame_number": self.frame_count
        }
        
        self.violations.append(violation)
        self.last_violation_time[violation_type] = current_time
        
        print(f"[{self.meeting_id}] Violation: {violation_type} - {message}")
        return violation

def get_head_pose(landmarks, frame_shape):
    """
    Calculate head pose angles using facial landmarks
    Returns: (pitch, yaw, roll) in degrees
    """
    # 2D image points
    image_points = np.array([
        landmarks[30],  # Nose tip
        landmarks[8],   # Chin
        landmarks[36],  # Left eye left corner
        landmarks[45],  # Right eye right corner
        landmarks[48],  # Left mouth corner
        landmarks[54]   # Right mouth corner
    ], dtype="double")
    
    # 3D model points
    model_points = np.array([
        (0.0, 0.0, 0.0),             # Nose tip
        (0.0, -330.0, -65.0),        # Chin
        (-225.0, 170.0, -135.0),     # Left eye left corner
        (225.0, 170.0, -135.0),      # Right eye right corner
        (-150.0, -150.0, -125.0),    # Left mouth corner
        (150.0, -150.0, -125.0)      # Right mouth corner
    ])
    
    # Camera internals
    size = frame_shape
    focal_length = size[1]
    center = (size[1]/2, size[0]/2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype="double")
    
    dist_coeffs = np.zeros((4,1))
    
    # Solve PnP
    (success, rotation_vector, translation_vector) = cv2.solvePnP(
        model_points, 
        image_points, 
        camera_matrix, 
        dist_coeffs, 
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    
    # Convert rotation vector to rotation matrix
    rotation_mat, _ = cv2.Rodrigues(rotation_vector)
    
    # Calculate Euler angles
    pose_mat = cv2.hconcat((rotation_mat, translation_vector))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(pose_mat)
    
    pitch = euler_angles[0][0]
    yaw = euler_angles[1][0]
    roll = euler_angles[2][0]
    
    return pitch, yaw, roll

def get_eye_gaze(landmarks):
    """
    Estimate gaze direction from eye landmarks
    Returns: (horizontal_gaze, vertical_gaze) normalized -1 to 1
    """
    # Left eye
    left_eye = landmarks[36:42]
    left_eye_center = np.mean(left_eye, axis=0)
    
    # Right eye
    right_eye = landmarks[42:48]
    right_eye_center = np.mean(right_eye, axis=0)
    
    # Pupil approximation (center of eye region)
    eye_center = (left_eye_center + right_eye_center) / 2
    
    # Calculate relative position within eye region
    left_corner = landmarks[36]
    right_corner = landmarks[45]
    top_point = (landmarks[37] + landmarks[38] + landmarks[43] + landmarks[44]) / 4
    bottom_point = (landmarks[41] + landmarks[40] + landmarks[47] + landmarks[46]) / 4
    
    eye_width = np.linalg.norm(right_corner - left_corner)
    eye_height = np.linalg.norm(top_point - bottom_point)
    
    # Normalized gaze (-1 to 1, where 0 is center)
    horizontal_gaze = (eye_center[0] - left_corner[0]) / eye_width - 0.5
    vertical_gaze = (eye_center[1] - top_point[1]) / eye_height - 0.5
    
    return horizontal_gaze * 2, vertical_gaze * 2

def detect_mobile_phone(frame):
    """
    Detect mobile phones using YOLO model
    Returns: list of detections with confidence scores
    """
    results = yolo_model(frame, conf=MOBILE_CONFIDENCE_THRESHOLD)
    
    detections = []
    for result in results:
        for box in result.boxes:
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            
            detections.append({
                "confidence": confidence,
                "bbox": box.xyxy[0].tolist()
            })
    
    return detections

def analyze_frame(frame, monitor):
    """
    Analyze a single frame for proctoring violations
    Returns: list of violations detected
    """
    violations = []
    monitor.frame_count += 1
    
    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    faces = detector(gray)
    
    if len(faces) == 0:
        violation = monitor.add_violation(
            "no_face",
            "No face detected in frame",
            severity="high"
        )
        if violation:
            violations.append(violation)
        return violations
    
    if len(faces) > 1:
        violation = monitor.add_violation(
            "multiple_faces",
            f"{len(faces)} faces detected - only candidate should be visible",
            severity="high"
        )
        if violation:
            violations.append(violation)
    
    # Analyze first (main) face
    face = faces[0]
    landmarks = predictor(gray, face)
    
    # Convert landmarks to numpy array
    landmark_points = np.array([[p.x, p.y] for p in landmarks.parts()])
    
    # Check head pose
    pitch, yaw, roll = get_head_pose(landmark_points, frame.shape)
    
    if abs(yaw) > HEAD_POSE_THRESHOLD:
        direction = "left" if yaw < 0 else "right"
        violation = monitor.add_violation(
            "head_pose",
            f"Head turned {direction} ({abs(yaw):.1f}°)",
            severity="medium" if abs(yaw) < HEAD_POSE_THRESHOLD * 1.5 else "high"
        )
        if violation:
            violations.append(violation)
    
    if abs(pitch) > HEAD_POSE_THRESHOLD:
        direction = "down" if pitch < 0 else "up"
        violation = monitor.add_violation(
            "head_pose",
            f"Head tilted {direction} ({abs(pitch):.1f}°)",
            severity="medium" if abs(pitch) < HEAD_POSE_THRESHOLD * 1.5 else "high"
        )
        if violation:
            violations.append(violation)
    
    # Check gaze
    h_gaze, v_gaze = get_eye_gaze(landmark_points)
    
    if abs(h_gaze) > 0.4:
        direction = "left" if h_gaze < 0 else "right"
        violation = monitor.add_violation(
            "gaze",
            f"Looking {direction} away from screen",
            severity="medium"
        )
        if violation:
            violations.append(violation)
    
    if abs(v_gaze) > 0.4:
        direction = "down" if v_gaze < 0 else "up"
        violation = monitor.add_violation(
            "gaze",
            f"Looking {direction} away from screen",
            severity="medium"
        )
        if violation:
            violations.append(violation)
    
    # Detect mobile phones
    mobile_detections = detect_mobile_phone(frame)
    
    if len(mobile_detections) > 0:
        max_conf = max([d["confidence"] for d in mobile_detections])
        violation = monitor.add_violation(
            "mobile",
            f"Mobile phone detected (confidence: {max_conf:.2f})",
            severity="high"
        )
        if violation:
            violations.append(violation)
    
    return violations

@app.route('/start_session', methods=['POST'])
def start_session():
    """Initialize a new proctoring session"""
    data = request.json
    meeting_id = data.get('meetingId')
    
    if not meeting_id:
        return jsonify({"error": "meetingId is required"}), 400
    
    monitor = ProctoringMonitor(meeting_id)
    sessions[meeting_id] = monitor
    violation_logs[meeting_id] = []
    
    print(f"Started proctoring session for {meeting_id}")
    
    return jsonify({
        "status": "success",
        "meetingId": meeting_id,
        "startTime": monitor.start_time.isoformat()
    })

@app.route('/end_session', methods=['POST'])
def end_session():
    """End a proctoring session"""
    data = request.json
    meeting_id = data.get('meetingId')
    
    if meeting_id in sessions:
        monitor = sessions[meeting_id]
        end_time = datetime.now()
        duration = (end_time - monitor.start_time).total_seconds()
        
        # Save final report
        report = {
            "meetingId": meeting_id,
            "startTime": monitor.start_time.isoformat(),
            "endTime": end_time.isoformat(),
            "duration": duration,
            "totalFrames": monitor.frame_count,
            "totalViolations": len(monitor.violations),
            "violations": monitor.violations
        }
        
        # Save to file
        os.makedirs('reports', exist_ok=True)
        with open(f'reports/{meeting_id}_report.json', 'w') as f:
            json.dump(report, f, indent=2)
        
        del sessions[meeting_id]
        print(f"Ended proctoring session for {meeting_id}")
        
        return jsonify(report)
    
    return jsonify({"error": "Session not found"}), 404

@app.route('/analyze_frame', methods=['POST'])
def analyze_frame_endpoint():
    """Analyze a single frame for violations"""
    try:
        meeting_id = request.form.get('meetingId')
        
        if not meeting_id:
            return jsonify({"error": "meetingId is required"}), 400
        
        if meeting_id not in sessions:
            return jsonify({"error": "Session not started"}), 404
        
        # Get frame data
        frame_file = request.files.get('frame')
        
        if not frame_file:
            return jsonify({"error": "No frame provided"}), 400
        
        # Convert to numpy array
        file_bytes = np.frombuffer(frame_file.read(), np.uint8)
        frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        if frame is None:
            return jsonify({"error": "Invalid image data"}), 400
        
        # Analyze frame
        monitor = sessions[meeting_id]
        violations = analyze_frame(frame, monitor)
        
        # Store violations
        if violations:
            violation_logs[meeting_id].extend(violations)
        
        return jsonify({
            "status": "success",
            "meetingId": meeting_id,
            "frameNumber": monitor.frame_count,
            "violations": violations,
            "totalViolations": len(monitor.violations)
        })
        
    except Exception as e:
        print(f"Error analyzing frame: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/get_report/<meeting_id>', methods=['GET'])
def get_report(meeting_id):
    """Get proctoring report for a session"""
    try:
        report_path = f'reports/{meeting_id}_report.json'
        
        if os.path.exists(report_path):
            with open(report_path, 'r') as f:
                report = json.load(f)
            return jsonify(report)
        
        if meeting_id in sessions:
            monitor = sessions[meeting_id]
            return jsonify({
                "meetingId": meeting_id,
                "startTime": monitor.start_time.isoformat(),
                "totalFrames": monitor.frame_count,
                "totalViolations": len(monitor.violations),
                "violations": monitor.violations
            })
        
        return jsonify({"error": "Report not found"}), 404
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "activeSessions": len(sessions),
        "modelsLoaded": True
    })

@app.route('/', methods=['GET'])
def home():
    return jsonify({
        "service": "AI Interview Proctoring API",
        "version": "1.0.0",
        "endpoints": [
            "/start_session",
            "/end_session",
            "/analyze_frame",
            "/get_report/<meeting_id>",
            "/health"
        ]
    })

if __name__ == '__main__':
    # Create necessary directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('reports', exist_ok=True)
    os.makedirs('log', exist_ok=True)
    
    print("="*50)
    print("AI Interview Proctoring Server")
    print("="*50)
    print("Starting server on http://localhost:5000")
    print("Make sure the following models are in the 'models' folder:")
    print("  - shape_predictor_68_face_landmarks.dat")
    print("  - best_yolov12.pt (or best_yolov8.pt)")
    print("="*50)
    
    app.run(host='0.0.0.0', port=5001, debug=True)