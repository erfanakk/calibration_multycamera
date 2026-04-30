import pickle
from pprint import pprint
from cameraInfo import *


pkl_path = r"C:\Users\ASIA LAPTOP.COM\Desktop\codes\calibration_multycamera\src\data\calibrationMatrix\calibration.pkl"   

with open(pkl_path, "rb") as f:
    data = pickle.load(f)
print("Loaded type:", type(data))

if isinstance(data, list):
    for i, cam in enumerate(data, 1):
        print(f"\n--- Camera object {i} ---")
        print("camera_number:", getattr(cam, "camera_number", None))
        print("chessboard_size:", getattr(cam, "chessboard_size", None))
        print("mtx:\n", getattr(cam, "mtx", None))
        print("dist:\n", getattr(cam, "dist", None))
        print("newcameramtx:\n", getattr(cam, "newcameramtx", None))
        print("roi:", getattr(cam, "roi", None))
        print("rvecs:", getattr(cam, "rvecs", None))
        print("tvecs:", getattr(cam, "tvecs", None))
else:
    print(data)
    
    
import sys, os
current_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.abspath(os.path.join(current_path, os.pardir))
sys.path.append(parent_path)
from utils.utils import load_pickle
data = load_pickle(pkl_path)

for cam in data:
    print("\nCamera:", cam.camera_number)
    print("mtx:\n", cam.mtx)
    print("dist:\n", cam.dist)
    print("newcameramtx:\n", cam.newcameramtx)
    print("roi:", cam.roi)