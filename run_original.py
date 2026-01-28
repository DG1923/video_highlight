import argparse
import sys
import os
import time

# Ensure we can find the package
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from original_standalone.predict import make_pred_csv
from original_standalone.visualize import get_trajectory

def main():
    parser = argparse.ArgumentParser(description='TrackNet-Pickleball Original Standalone Inference')
    parser.add_argument('--video', type=str, required=True, help='Path to input video')
    parser.add_argument('--output', type=str, required=True, help='Path to output video')
    parser.add_argument('--weights', type=str, default='TrackNet_Keras/weights_k14_epoch19', help='Path to model weights')
    parser.add_argument('--temp_csv', type=str, default='original_predict.csv', help='Path to temporary CSV')
    parser.add_argument('--limit', type=int, default=None, help='Limit processing to N frames')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.video):
        print(f"Error: Video file not found: {args.video}")
        sys.exit(1)
        
    # 1. Predict
    print(f"Running Original Prediction on {args.video}...")
    start_time = time.time()
    
    csv_path = make_pred_csv(args.temp_csv, args.video, args.weights, limit_frames=args.limit)
    
    # 2. Visualize
    print(f"Generating Output Video using Original Logic...")
    get_trajectory(csv_path, args.video, args.output, limit_frames=args.limit)
    
    end_time = time.time()
    total_time = end_time - start_time
    
    print(f"\nPipeline Complete!")
    print(f"Total Time: {total_time:.2f}s")
    print(f"Result saved to {args.output}")

if __name__ == "__main__":
    main()
