import cv2
import numpy as np


def postprocess(feature_map, scale=1):
    feature_map *= 255
    feature_map = feature_map.reshape((360, 640))
    feature_map = feature_map.astype(np.uint8)
    _, heatmap = cv2.threshold(feature_map, 127, 255, cv2.THRESH_BINARY)
    circles = cv2.HoughCircles(
        heatmap,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=1,
        param1=30,
        param2=1,
        minRadius=1,
        maxRadius=10,
    )
    x, y = None, None
    if circles is not None and len(circles) == 1:
        x = circles[0][0][0] * scale
        y = circles[0][0][1] * scale
    return x, y
