import cv2
import numpy as np
import time
from PIL import Image
from tensorflow.keras.utils import img_to_array, array_to_img
from .model import TrackNet3, custom_loss
from tensorflow.keras.models import load_model

WIDTH = 512
HEIGHT = 288

def make_pred_csv(predict_csv_dir, vid_dir, weights_path, limit_frames=None):
    print(f"Loading model from {weights_path}...")
    model = load_model(weights_path, custom_objects={'custom_loss': custom_loss})
    
    start = time.time()
    f = open(predict_csv_dir, 'w')
    f.write('Frame,Visibility,X,Y\n')
    
    cap = cv2.VideoCapture(vid_dir)
    cap.set(1, 0) # set to 0'th frame                             
    success, image1 = cap.read()
    success, image2 = cap.read()
    success, image3 = cap.read()
    
    if not success:
        print("Error: Could not read first 3 frames.")
        return
        
    ratio = image1.shape[0] / HEIGHT
    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    count = 0
    
    print(f"Starting prediction on {num_frames} frames...")
    
    while success:
        if limit_frames and count >= limit_frames:
            break
        unit = []
        # Adjust BGR format (cv2) to RGB format (PIL)
        x1 = image1[...,::-1]
        x2 = image2[...,::-1]
        x3 = image3[...,::-1]
        
        # Convert np arrays to PIL images
        x1 = array_to_img(x1)
        x2 = array_to_img(x2)
        x3 = array_to_img(x3)
        
        # Resize the images (Using PIL resize as per original repo)
        x1 = x1.resize(size=(WIDTH, HEIGHT))
        x2 = x2.resize(size=(WIDTH, HEIGHT))
        x3 = x3.resize(size=(WIDTH, HEIGHT))
        
        # Convert images to np arrays and adjust to channels first
        x1 = np.moveaxis(img_to_array(x1), -1, 0)
        x2 = np.moveaxis(img_to_array(x2), -1, 0)
        x3 = np.moveaxis(img_to_array(x3), -1, 0)
        
        # Create data (NCHW stacking)
        unit.extend([x1[0], x1[1], x1[2], x2[0], x2[1], x2[2], x3[0], x3[1], x3[2]])
        
        unit = np.asarray(unit)	
        unit = unit.reshape((1, 9, HEIGHT, WIDTH))
        unit = unit.astype('float32')
        unit /= 255
        
        y_pred = model.predict(unit, batch_size=1, verbose=0)
        y_pred = y_pred > 0.5
        y_pred = y_pred.astype('float32')
        h_pred = y_pred[0] * 255
        h_pred = h_pred.astype('uint8')
        
        for i in range(3):
            if i == 0:
                image = image1
            elif i == 1:
                image = image2
            elif i == 2:
                image = image3
                
            if np.amax(h_pred[i]) <= 0:
                f.write(str(count) + ',0,-1,-1\n')
            else:
                (cnts, _) = cv2.findContours(h_pred[i].copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                rects = [cv2.boundingRect(ctr) for ctr in cnts]
                max_area_idx = 0
                max_area = rects[max_area_idx][2] * rects[max_area_idx][3]
                for j in range(len(rects)):
                    area = rects[j][2] * rects[j][3]
                    if area > max_area:
                        max_area_idx = j
                        max_area = area
                target = rects[max_area_idx]
                (cx_pred, cy_pred) = (int(ratio * (target[0] + target[2] / 2)), int(ratio * (target[1] + target[3] / 2)))
                f.write(str(count) + ',1,' + str(cx_pred) + ',' + str(cy_pred) + '\n')
            count += 1
            
        success, image1 = cap.read()
        success, image2 = cap.read()
        success, image3 = cap.read()
        
        if count % 300 == 0:
            print(f"Processed {count}/{num_frames} frames...")
            
    f.close()
    cap.release()
    end = time.time()
    print(f"\tVideo had {num_frames} frames. Predicted {count} frames.") 
    print(f"\tDone in {round(end - start, 2)} seconds")
    return predict_csv_dir
