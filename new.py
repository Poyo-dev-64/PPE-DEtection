import cv2
from ultralytics import YOLO

MODEL_PATH = "best.pt"
CONFIDENCE_THRESHOLD = 0.5

model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise IOError("Cannot open webcam")

print("Press 'q' to quit...")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    model.fuse()
    results = next(model(frame, conf=CONFIDENCE_THRESHOLD, imgsz=320, stream=True))
    annotated_frame = results.plot()

    cv2.imshow("YOLOv8 Detection", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
