import argparse
import sys
import os
import time

# Ensure we can find the package
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from original_standalone.predict import run_prediction
from original_standalone.postprocess import postprocess, write_csv
from original_standalone.visualize import get_trajectory

def main():
    parser = argparse.ArgumentParser(description='TrackNet-Pickleball Ball Tracking Pipeline')
    parser.add_argument('--video', type=str, required=True, help='Path to input video')
    parser.add_argument('--output_csv', type=str, default='data/outputs/ball_detection_output.csv', help='Path to output CSV')
    parser.add_argument('--output_video', type=str, default=None, help='Path to output visualization video (optional)')
    parser.add_argument('--weights', type=str, default='models/weights_k14_epoch19', help='Path to model weights')
    parser.add_argument('--limit', type=int, default=None, help='Limit processing to N frames')
    parser.add_argument('--no_smooth', action='store_true', help='Disable trajectory smoothing')
    parser.add_argument('--smooth_window', type=int, default=5, help='Smoothing window size')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.video):
        print(f"Error: Video file not found: {args.video}")
        sys.exit(1)
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
    
    print("=" * 60)
    print("TrackNet Ball Tracking Pipeline")
    print("=" * 60)
    
    start_time = time.time()
    
    # 1. Run Prediction
    print(f"\n[Phase 1] Running prediction on {args.video}...")
    detections, fps = run_prediction(args.video, args.weights, limit_frames=args.limit)
    
    if not detections:
        print("Error: No detections returned.")
        sys.exit(1)
    
    # 2. Post-process
    print(f"\n[Phase 2] Post-processing {len(detections)} detections...")
    enhanced = postprocess(
        detections, 
        fps, 
        smooth=not args.no_smooth,
        window_size=args.smooth_window
    )
    
    # 3. Write CSV
    print(f"\n[Phase 3] Writing output CSV...")
    write_csv(enhanced, args.output_csv)
    
    # 4. Optional: Generate visualization video
    if args.output_video:
        print(f"\n[Phase 4] Generating visualization video...")
        # Write temp CSV for visualizer (it expects old format)
        temp_csv = '/tmp/temp_ball_track.csv'
        with open(temp_csv, 'w') as f:
            f.write('Frame,Visibility,X,Y\n')
            for det in enhanced:
                vis = 1 if det['visibility'] == 'visible' else 0
                f.write(f"{det['frame_id']},{vis},{det['ball_x']},{det['ball_y']}\n")
        
        get_trajectory(temp_csv, args.video, args.output_video, limit_frames=args.limit)
        os.remove(temp_csv)
    
    end_time = time.time()
    total_time = end_time - start_time
    
    # Summary
    print("\n" + "=" * 60)
    print("Pipeline Complete!")
    print("=" * 60)
    print(f"Total Time: {total_time:.2f}s")
    print(f"Frames Processed: {len(detections)}")
    print(f"Average FPS: {len(detections) / total_time:.1f}")
    
    # Detection stats
    visible_count = sum(1 for d in enhanced if d['visibility'] == 'visible')
    detection_rate = visible_count / len(enhanced) * 100
    print(f"Detection Rate: {detection_rate:.1f}% ({visible_count}/{len(enhanced)} frames)")
    
    print(f"\nOutput saved to: {args.output_csv}")
    if args.output_video:
        print(f"Visualization saved to: {args.output_video}")

if __name__ == "__main__":
    main()
