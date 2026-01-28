import os
import queue
import cv2
import numpy as np
from PIL import Image, ImageDraw
import csv

def get_trajectory(predict_csv_dir, vid_dir, trajectory_dir, limit_frames=None):
    # read in predictions
    with open(predict_csv_dir) as csvfile:
        readCSV = csv.reader(csvfile, delimiter=',')
        frames = []
        x, y = [], []
        list1 = []
        for row in readCSV:
            list1.append(row)
        for i in range(1, len(list1)):
            frames += [int(list1[i][0])]
            x += [int(float(list1[i][2]))]
            y += [int(float(list1[i][3]))]
    
    num_preds = len(x)
    # make queue to draw trajectory (8 frames)
    q = queue.deque()
    for i in range(0, 8):
        q.appendleft(None)

    # get video fps & video size
    currentFrame = 0
    video = cv2.VideoCapture(vid_dir)
    fps = int(video.get(cv2.CAP_PROP_FPS))
    num_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    output_width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    output_height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    output_video = cv2.VideoWriter(trajectory_dir, fourcc, fps, (output_width, output_height))
    
    video.set(1, currentFrame)

    print(f"\tnum_frames: {num_frames}, num_preds: {num_preds}")

    # The original notebook writes the first 2 frames without processing
    ret, img1 = video.read()
    if ret:
        output_video.write(img1)
        currentFrame += 1
    
    ret, img = video.read()
    if ret:
        output_video.write(img)
        currentFrame += 1

    while (currentFrame < num_preds and currentFrame < num_frames):
        if limit_frames and currentFrame >= limit_frames:
            break
            
        ret, img = video.read()
        if not ret: 
            break
            
        PIL_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)   
        PIL_image = Image.fromarray(PIL_image)
        
        # Original logic uses 0 as 'no detection' coordinate check
        if x[currentFrame] != -1 and y[currentFrame] != -1: # CSV uses -1 for no detection in my predict.py
            q.appendleft([x[currentFrame], y[currentFrame]])
            q.pop()
        else:
            q.appendleft(None)
            q.pop()
            
        for i in range(0, 8):
            if q[i] is not None:
                draw_x = q[i][0]
                draw_y = q[i][1]
                bbox = (draw_x - 2, draw_y - 2, draw_x + 2, draw_y + 2)
                draw = ImageDraw.Draw(PIL_image)
                draw.ellipse(bbox, outline='yellow')
                del draw
        
        opencvImage = cv2.cvtColor(np.array(PIL_image), cv2.COLOR_RGB2BGR)
        output_video.write(opencvImage)
        currentFrame += 1
        
    video.release()
    output_video.release()
    print(f"\tFinished on frame {currentFrame}")
