from ultralytics import YOLO
import cv2
import tkinter as tk
from tkinter import filedialog
import requests
import time

# ---------------- FILE PICKER ----------------
root = tk.Tk()
root.withdraw()

video_path = filedialog.askopenfilename(
    title="Select a Video",
    filetypes=[("Video Files", "*.mp4 *.avi *.mov")]
)

# ---------------- MODEL ----------------
model = YOLO(r"C:\Users\Tumux\Desktop\STEAM_test_9th\fine_tuned_gun_detection\fine_tuned_weights\best.pt")

# ---------------- SERVER ----------------
SERVER_URL = "http://192.168.161.98:5000/upload"  # 

def check_server():
    try:
        response = requests.get(SERVER_URL.replace("/upload", "/"), timeout=2)
        return True
    except:
        return False

#  CHECK SERVER BEFORE START
print("Checking server connection...")
server_ready = check_server()

if server_ready:
    print(" Server is running. Starting detection...")
else:
    print(" Server NOT reachable. Detection will run, but no images will be sent.")

# ---------------- VIDEO ----------------
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error opening video")
    exit()

frame_skip = 3
frame_count = 0

last_sent_time = 0
cooldown = 2  # seconds

# ---------------- LOOP ----------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    if frame_count % frame_skip != 0:
        continue

    frame = cv2.resize(frame, (416, 416))

    # Inference
    results = model(frame, conf=0.4, imgsz=416, verbose=False)
    annotated_frame = results[0].plot()

    weapon_detected = False

    #  CHECK DETECTIONS
    for r in results:
        if r.boxes is not None:
            for cls in r.boxes.cls:
                class_name = model.names[int(cls)]

                if class_name.lower() in ["gun", "Guns", "knife","pistol"]:
                    weapon_detected = True

    #  SEND ONLY IF SERVER IS READY
    current_time = time.time()

    if server_ready and weapon_detected and (current_time - last_sent_time > cooldown):

        _, img_encoded = cv2.imencode('.jpg', annotated_frame)

        try:
            requests.post(
                SERVER_URL,
                files={"image": img_encoded.tobytes()},
                timeout=2
            )
            print(" Image sent ")
            last_sent_time = current_time

        except:
            print(" Send failed (server might have stopped)")

    # DISPLAY
    cv2.imshow("YOLO Video Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()