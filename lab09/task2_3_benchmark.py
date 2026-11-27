"""Tasks 2 & 3: YOLOv3 vs SSD vs RetinaNet on the SAME frames.
Measures FPS, inference time/frame, mean confidence, #detections, model size.
Install:  pip install ultralytics torch torchvision opencv-python
Set SOURCE to 0 (webcam) or a video/image path. Annotated samples are saved."""
import os, time
import cv2, torch
import torchvision.transforms.functional as TF
from ultralytics import YOLO
from torchvision.models.detection import (
    ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights,
    retinanet_resnet50_fpn, RetinaNet_ResNet50_FPN_Weights)

SOURCE, N_FRAMES, CONF = 0, 30, 0.5
DEV = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs("outputs", exist_ok=True)

# ---- 1. grab frames once so every model sees identical input ----
cap = cv2.VideoCapture(SOURCE)
frames = []
while len(frames) < N_FRAMES:
    ok, f = cap.read()
    if not ok:
        break
    frames.append(f)
    time.sleep(0.05)               # small gap -> slightly varied frames from a webcam
cap.release()
print(f"Collected {len(frames)} frames, device = {DEV}")

# ---- 2. each model gets a function: BGR frame -> [(x1,y1,x2,y2,label,score)] ----
def make_yolov3():
    m = YOLO("yolov3u.pt")         # Ultralytics' YOLOv3 build; verify the name if download fails
    def run(frame):
        r = m(frame, conf=CONF, verbose=False)[0]
        return [(*map(int, b.xyxy[0]), r.names[int(b.cls[0])], float(b.conf[0])) for b in r.boxes]
    size_mb = os.path.getsize("yolov3u.pt") / 1e6 if os.path.exists("yolov3u.pt") else float("nan")
    params = sum(p.numel() for p in m.model.parameters())
    return run, params, size_mb

def make_tv(builder, weights_enum):
    w = weights_enum.DEFAULT       # COCO-pretrained weights
    m = builder(weights=w).eval().to(DEV)
    cats = w.meta["categories"]    # torchvision label ids -> names
    @torch.no_grad()
    def run(frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)   # OpenCV is BGR, torchvision wants RGB
        out = m([TF.to_tensor(rgb).to(DEV)])[0]
        return [(*map(int, b.tolist()), cats[int(l)], float(s))
                for b, l, s in zip(out["boxes"], out["labels"], out["scores"]) if s >= CONF]
    params = sum(p.numel() for p in m.parameters())
    return run, params, params * 4 / 1e6   # fp32 = 4 bytes per parameter

models = {
    "YOLOv3":    make_yolov3(),
    "SSD (MobileNetV3-Lite)": make_tv(ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights),
    "RetinaNet (R50-FPN)":    make_tv(retinanet_resnet50_fpn, RetinaNet_ResNet50_FPN_Weights),
}

def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()   # GPU is async; without this, timings are wrong

# ---- 3. benchmark ----
rows = []
for name, (run, params, size_mb) in models.items():
    run(frames[0])                 # warm-up: first call is slow (allocation, caching)
    times, confs, counts = [], [], []
    for f in frames:
        sync(); t0 = time.perf_counter()
        dets = run(f)
        sync(); times.append(time.perf_counter() - t0)
        confs += [d[5] for d in dets]; counts.append(len(dets))

    ms = 1000 * sum(times) / len(times)
    rows.append((name, ms, 1000 / ms, sum(confs) / max(len(confs), 1),
                 sum(counts) / len(counts), params / 1e6, size_mb))

    img = frames[0].copy()         # save a sample with boxes + labels + scores
    for x1, y1, x2, y2, lab, sc in run(frames[0]):
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 2)
        cv2.putText(img, f"{lab} {sc:.2f}", (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
    cv2.imwrite(f"outputs/{name.split()[0]}.jpg", img)

print(f"\n{'Model':26}{'ms/frame':>10}{'FPS':>8}{'meanConf':>10}{'dets/frm':>10}{'Params(M)':>11}{'Size(MB)':>10}")
for r in rows:
    print(f"{r[0]:26}{r[1]:10.1f}{r[2]:8.1f}{r[3]:10.2f}{r[4]:10.1f}{r[5]:11.1f}{r[6]:10.1f}")
