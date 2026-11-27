"""Task 1: live YOLO detection on a webcam (detect your lab assets)."""
import time
import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")        # 'n' = nano: smallest and fastest; auto-downloads
class_names = model.names         # COCO class id -> name (laptop, mouse, bottle...)

cap = cv2.VideoCapture(0)         # 0 = default webcam
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

prev = time.perf_counter()
while True:
    ok, img = cap.read()
    if not ok:
        break

    # conf=0.4 drops detections the model is less than 40% sure about
    results = model(img, conf=0.4, verbose=False)

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])   # corner coordinates
        conf = float(box.conf[0])                # confidence 0..1
        label = f"{class_names[int(box.cls[0])]} {conf:.2f}"
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 2)
        cv2.putText(img, label, (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    now = time.perf_counter()
    cv2.putText(img, f"FPS: {1 / (now - prev):.1f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    prev = now

    cv2.imshow("YOLO Webcam", img)
    if cv2.waitKey(1) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
