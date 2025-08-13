import cv2
import onnxruntime as ort
import numpy as np

CLASSES = ['Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask', 'NO-Safety Vest',
           'Person', 'Safety Cone', 'Safety Vest', 'machinery', 'vehicle']

MODEL_PATH = "best.onnx"
CONF_THR = 0.5
IOU_THR = 0.4
IMG_SIZE = 224

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def xywh2xyxy(x):
    y = np.copy(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2  # x1
    y[:, 1] = x[:, 1] - x[:, 3] / 2  # y1
    y[:, 2] = x[:, 0] + x[:, 2] / 2  # x2
    y[:, 3] = x[:, 1] + x[:, 3] / 2  # y2
    return y

def nms(boxes, scores, iou_thr):
    idxs = scores.argsort()[::-1]
    keep = []
    while idxs.size > 0:
        i = idxs[0]
        keep.append(i)
        if idxs.size == 1:
            break
        xx1 = np.maximum(boxes[i, 0], boxes[idxs[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[idxs[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[idxs[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[idxs[1:], 3])
        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        inter = w * h
        iou = inter / ( (boxes[i, 2]-boxes[i,0])*(boxes[i, 3]-boxes[i,1]) + 
                        (boxes[idxs[1:], 2]-boxes[idxs[1:],0])*(boxes[idxs[1:], 3]-boxes[idxs[1:],1]) - inter)
        idxs = idxs[1:][iou <= iou_thr]
    return keep

session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise IOError("Cannot open webcam")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    ih, iw = frame.shape[:2]
    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img_in = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img_in = np.transpose(img_in, (2, 0, 1))[None]

    preds = session.run(None, {input_name: img_in})[0]
    preds = np.transpose(preds[0], (1, 0))  # (1029, 14)
    boxes = xywh2xyxy(preds[:, 0:4])
    conf = sigmoid(preds[:, 4])
    cls_scores = sigmoid(preds[:, 5:])
    cls_ids = np.argmax(cls_scores, axis=1)
    cls_conf = cls_scores[np.arange(len(cls_scores)), cls_ids]
    scores = conf * cls_conf

    mask = scores >= CONF_THR
    boxes = boxes[mask]
    scores = scores[mask]
    cls_ids = cls_ids[mask]

    # Scale boxes back to original frame size
    scale_w, scale_h = iw / IMG_SIZE, ih / IMG_SIZE
    boxes[:, [0, 2]] *= scale_w
    boxes[:, [1, 3]] *= scale_h

    keep = nms(boxes, scores, IOU_THR)
    for i in keep:
        x1, y1, x2, y2 = boxes[i].astype(int)
        label = f"{CLASSES[cls_ids[i]]} {scores[i]:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(frame, label, (x1, y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

    cv2.imshow("PPE Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
