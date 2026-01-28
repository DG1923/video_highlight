"""
Post-processing module for ball tracking detections.
Implements trajectory smoothing, speed/acceleration calculation, and visibility classification.
"""
import math
import csv

def smooth_trajectory(detections, window_size=5):
    """
    Apply moving average smoothing to ball positions.
    Only smooths detected positions (x, y != -1).
    """
    smoothed = []
    n = len(detections)
    
    for i, det in enumerate(detections):
        if det['ball_x'] == -1 or det['ball_y'] == -1:
            smoothed.append(det.copy())
            continue
        
        # Collect valid neighbors within window
        x_vals, y_vals = [], []
        half_window = window_size // 2
        
        for j in range(max(0, i - half_window), min(n, i + half_window + 1)):
            if detections[j]['ball_x'] != -1 and detections[j]['ball_y'] != -1:
                x_vals.append(detections[j]['ball_x'])
                y_vals.append(detections[j]['ball_y'])
        
        if x_vals:
            smoothed_det = det.copy()
            smoothed_det['ball_x'] = sum(x_vals) / len(x_vals)
            smoothed_det['ball_y'] = sum(y_vals) / len(y_vals)
            smoothed.append(smoothed_det)
        else:
            smoothed.append(det.copy())
    
    return smoothed


def compute_speed(detections, fps):
    """
    Compute speed in pixels/second between consecutive frames.
    """
    for i, det in enumerate(detections):
        if i == 0:
            det['speed'] = 0.0
            continue
        
        prev = detections[i - 1]
        
        # If either detection is missing, speed is unavailable
        if det['ball_x'] == -1 or prev['ball_x'] == -1:
            det['speed'] = -1.0
            continue
        
        # Euclidean distance
        dx = det['ball_x'] - prev['ball_x']
        dy = det['ball_y'] - prev['ball_y']
        distance = math.sqrt(dx * dx + dy * dy)
        
        # Speed in pixels/second
        det['speed'] = distance * fps
    
    return detections


def classify_acceleration(detections):
    """
    Classify acceleration based on speed thresholds.
    - slow: speed < 200 px/s
    - medium: 200 <= speed < 500 px/s
    - fast: 500 <= speed < 1000 px/s
    - extreme_fast: speed >= 1000 px/s
    """
    for det in detections:
        speed = det.get('speed', -1)
        
        if speed < 0:
            det['acceleration'] = 'unknown'
        elif speed < 200:
            det['acceleration'] = 'slow'
        elif speed < 500:
            det['acceleration'] = 'medium'
        elif speed < 1000:
            det['acceleration'] = 'fast'
        else:
            det['acceleration'] = 'extreme_fast'
    
    return detections


def classify_visibility(detections, confidence_threshold=0.5, consecutive_missing_threshold=10):
    """
    Classify visibility status:
    - visible: confidence > threshold and position within frame
    - occluded: low confidence but recent detections exist
    - out_of_frame: no detection for many consecutive frames
    """
    consecutive_missing = 0
    
    for i, det in enumerate(detections):
        confidence = det.get('confidence', 0)
        ball_x = det.get('ball_x', -1)
        ball_y = det.get('ball_y', -1)
        frame_w = det.get('frame_width', 1920)
        frame_h = det.get('frame_height', 1080)
        
        # Check if detected
        if ball_x != -1 and ball_y != -1:
            consecutive_missing = 0
            
            # Check if within frame bounds (with margin)
            margin = 10
            in_bounds = (margin < ball_x < frame_w - margin) and (margin < ball_y < frame_h - margin)
            
            if confidence > confidence_threshold and in_bounds:
                det['visibility'] = 'visible'
            else:
                det['visibility'] = 'occluded'
        else:
            consecutive_missing += 1
            
            if consecutive_missing >= consecutive_missing_threshold:
                det['visibility'] = 'out_of_frame'
            else:
                det['visibility'] = 'occluded'
    
    return detections


def add_timestamps(detections, fps):
    """
    Add timestamp field based on frame_id and fps.
    """
    for det in detections:
        det['timestamp'] = det['frame_id'] / fps
    return detections


def postprocess(detections, fps, smooth=True, window_size=5):
    """
    Full post-processing pipeline.
    
    Args:
        detections: List of detection dicts from predict.py
        fps: Video frame rate
        smooth: Whether to apply trajectory smoothing
        window_size: Smoothing window size
    
    Returns:
        Enhanced detections with all computed fields
    """
    print("Running post-processing...")
    
    # 1. Add timestamps
    detections = add_timestamps(detections, fps)
    
    # 2. Smooth trajectory (optional)
    if smooth:
        print(f"  Applying trajectory smoothing (window={window_size})...")
        detections = smooth_trajectory(detections, window_size)
    
    # 3. Compute speed
    print("  Computing speed...")
    detections = compute_speed(detections, fps)
    
    # 4. Classify acceleration
    print("  Classifying acceleration...")
    detections = classify_acceleration(detections)
    
    # 5. Classify visibility
    print("  Classifying visibility...")
    detections = classify_visibility(detections)
    
    print("Post-processing complete.")
    return detections


def write_csv(detections, output_path):
    """
    Write detections to CSV in required format.
    """
    print(f"Writing output to {output_path}...")
    
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame_id', 'timestamp', 'ball_x', 'ball_y', 'visibility', 'confidence', 'speed', 'acceleration'])
        
        for det in detections:
            writer.writerow([
                det['frame_id'],
                f"{det['timestamp']:.3f}",
                f"{det['ball_x']:.1f}" if det['ball_x'] != -1 else -1,
                f"{det['ball_y']:.1f}" if det['ball_y'] != -1 else -1,
                det['visibility'],
                f"{det['confidence']:.2f}",
                f"{det['speed']:.1f}" if det['speed'] != -1 else -1,
                det['acceleration']
            ])
    
    print(f"  Wrote {len(detections)} rows.")
