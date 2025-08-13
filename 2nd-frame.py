import cv2
from ultralytics import YOLO
import time

model = YOLO("best.pt")
model.fuse()
CONF = 0.5
IMG_SIZE = 320

cap = cv2.VideoCapture(0)
frame_id = 0
last_result = None

while True:
    ret, frame = cap.read()
    if not ret:
        break
      

    frame_id += 1
    if frame_id % 4 == 0:  # Run inference every 4th frame
        t0 = time.time()
        results = model(frame, conf=CONF, imgsz=IMG_SIZE)
        last_result = results[0]
        print(f"Inference time: {(time.time()-t0)*1000:.1f} ms")

    # Use last_result if available
    if last_result is not None:
        annotated = last_result.plot()
    else:
        annotated = frame

    # Resize once for display
    annotated_resized = cv2.resize(annotated, (1280, 720))
    cv2.imshow("YOLO", annotated_resized)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
