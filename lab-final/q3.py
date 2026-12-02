"""Q3. Offline detection comparison and pose overlay."""
import csv
from pathlib import Path
from time import perf_counter

from common import cv, np, frames, load, save, setup


def iou(a, b):
    x1, y1 = np.maximum(a[:2], b[:2])
    x2, y2 = np.minimum(a[2:], b[2:])
    inter = max(0, x2-x1)*max(0, y2-y1)
    a_area = (a[2]-a[0])*(a[3]-a[1])
    b_area = (b[2]-b[0])*(b[3]-b[1])
    union = a_area+b_area-inter
    return inter/union if union > 0 else 0.


def nms(detections, threshold=.45):
    kept = []
    for box, score, label in sorted(detections, key=lambda d: d[1], reverse=True):
        if not any(label == k and iou(box, b) > threshold for b, _, k in kept):
            kept.append((box, score, label))
    return kept


def unletterbox(box, scale, pad_x, pad_y):
    return (np.asarray(box, dtype=float)-[pad_x,pad_y,pad_x,pad_y])/scale


def clipped(box, image):
    h,w = image.shape[:2]
    x1,y1,x2,y2 = box
    return (max(0., min(w, x1)), max(0., min(h, y1)),
            max(0., min(w, x2)), max(0., min(h, y2)))


def valid(box):
    return box[0] < box[2] and box[1] < box[3]


def boxes_overlay(image, detections):
    vis = image.copy()
    h,w = image.shape[:2]
    for box, score, label in detections:
        x1,y1,x2,y2 = np.rint(box).astype(int)
        cv.rectangle(vis, (x1,y1), (min(w-1,x2),min(h-1,y2)), (0,255,0), 2)
        caption = label if score is None else f"{label} {score:.2f}"
        cv.putText(vis, caption, (x1,max(15,y1-4)), cv.FONT_HERSHEY_SIMPLEX,
                   .45, (0,255,0), 1, cv.LINE_AA)
    return vis


# Original R-CNN outline made concrete up to proposals and matching.
# The remaining training stages are described in README.md.
def selective_search(image, limit=1000):
    if not hasattr(cv, "ximgproc"):
        raise RuntimeError("Selective Search requires opencv-contrib-python")
    search = cv.ximgproc.segmentation.createSelectiveSearchSegmentation()
    search.setBaseImage(image)
    search.switchToSelectiveSearchFast()
    return [(x,y,x+w,y+h) for x,y,w,h in search.process()[:limit]]


def proposal_targets(proposals, truth):
    for box in proposals:
        if not truth:
            yield box, "background", None
            continue
        gt, _, label = max(truth, key=lambda row: iou(box, row[0]))
        overlap = iou(box, gt)
        if overlap < .3:
            yield box, "background", None
        elif overlap >= .5:
            x1,y1,x2,y2 = box
            gx1,gy1,gx2,gy2 = gt
            w,h = x2-x1,y2-y1
            tw,th = gx2-gx1,gy2-gy1
            target = (((gx1+gx2)-(x1+x2))/(2*w), ((gy1+gy2)-(y1+y2))/(2*h),
                      np.log(tw/w), np.log(th/h))
            yield box, label, target


def read_annotations(path, key):
    grouped = {}
    with open(path, newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            box = tuple(float(row[k]) for k in ("x1","y1","x2","y2"))
            if not np.isfinite(box).all() or min(box) < 0 or not valid(box):
                raise ValueError(f"Invalid annotation: {row}")
            item = int(row[key]) if key == "frame" else row[key]
            grouped.setdefault(item, []).append((box, None, row["label"]))
    return grouped


def audit_dataset(cfg, out):
    annotation = read_annotations(cfg["image_annotations"], "file")
    images = np.array(sorted(annotation), dtype=str)
    if len(images) < 2:
        raise ValueError("Need at least two annotated images to split")
    rng = np.random.default_rng(42)
    rng.shuffle(images)
    cut = max(1, min(len(images)-1, int(.8*len(images))))
    (out/"train_images.txt").write_text("\n".join(images[:cut])+"\n")
    (out/"test_images.txt").write_text("\n".join(images[cut:])+"\n")
    for i,name in enumerate(images):
        image = load(Path(cfg["image_dir"])/name)
        truth = annotation[name]
        if any(tuple(b) != clipped(b,image) for b,_,_ in truth):
            raise ValueError(f"Box extends beyond image: {name}")
        if i < 4:
            save(out/f"ground_truth_{i}.png", boxes_overlay(image, truth))
        if i == 0:
            proposals = selective_search(image)
            targets = list(proposal_targets(proposals, truth))
            with (out/"rcnn_proposal_targets.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["x1","y1","x2","y2","label","dx","dy","dw","dh"])
                writer.writerows([*box,label,*(target if target is not None else [""]*4)]
                                 for box,label,target in targets)
            save(out/"rcnn_proposals.png",
                 boxes_overlay(image, [(box,None,"proposal") for box in proposals[:30]]))


class DarknetYolo:
    def __init__(self, spec):
        self.net = cv.dnn.readNetFromDarknet(spec["cfg"], spec["weights"])
        self.net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)
        self.layers = self.net.getUnconnectedOutLayersNames()
        self.names = Path(spec["names"]).read_text().splitlines()
        self.size = tuple(spec.get("input_size", [416,416]))
        self.bytes = Path(spec["weights"]).stat().st_size+Path(spec["cfg"]).stat().st_size

    def predict(self, image, cutoff):
        h,w = image.shape[:2]
        blob = cv.dnn.blobFromImage(image, 1/255, self.size, swapRB=True, crop=False)
        self.net.setInput(blob)
        start = perf_counter()
        outputs = self.net.forward(self.layers)
        elapsed = perf_counter()-start
        detections = []
        for output in outputs:
            for row in output:
                cid = int(np.argmax(row[5:]))
                # OpenCV Darknet Region class scores already incorporate objectness.
                score = float(row[5+cid])
                if score < cutoff:
                    continue
                cx,cy,bw,bh = row[:4]*[w,h,w,h]
                box = clipped((cx-bw/2,cy-bh/2,cx+bw/2,cy+bh/2), image)
                if valid(box):
                    detections.append((box,score,self.names[cid]))
        return nms(detections), elapsed


class TorchDetector:
    def __init__(self, name, spec):
        import torch
        from torchvision.models import detection
        factories = {
            "ssd": detection.ssd300_vgg16,
            "retinanet": detection.retinanet_resnet50_fpn,
            "pose": detection.keypointrcnn_resnet50_fpn,
        }
        enums = {
            "ssd": detection.SSD300_VGG16_Weights.DEFAULT,
            "retinanet": detection.RetinaNet_ResNet50_FPN_Weights.DEFAULT,
        }
        params = {"weights": None, "weights_backbone": None}
        if "num_classes" in spec:
            params["num_classes"] = spec["num_classes"]
        if name != "pose":
            params["score_thresh"] = 0.001  # apply the comparison cutoff below
        self.torch = torch
        self.model = factories[name](**params)
        state = torch.load(spec["weights"], map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()
        self.names = (Path(spec["names"]).read_text().splitlines()
                      if "names" in spec else enums[name].meta["categories"] if name in enums else [])
        self.bytes = Path(spec["weights"]).stat().st_size

    def forward(self, image):
        rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        t = self.torch.from_numpy(rgb).permute(2,0,1).float()/255
        start = perf_counter()
        with self.torch.inference_mode():
            result = self.model([t])[0]
        return result, perf_counter()-start

    def predict(self, image, cutoff):
        result, elapsed = self.forward(image)
        detections = []
        for box, score, label in zip(result["boxes"].tolist(), result["scores"].tolist(),
                                     result["labels"].tolist()):
            box = clipped(box,image)
            if score >= cutoff and valid(box):
                detections.append((box,score,self.names[label]))
        return detections, elapsed


def match_counts(predictions, gt, threshold, small_area):
    used = set()
    tp = small_tp = 0
    for box, _, label in sorted(predictions, key=lambda p: p[1], reverse=True):
        eligible = [(iou(box,b), i) for i,(b,_,c) in enumerate(gt) if i not in used and c == label]
        overlap, idx = max(eligible, default=(0, -1))
        if overlap >= threshold:
            used.add(idx)
            tp += 1
            b = gt[idx][0]
            small_tp += (b[2]-b[0])*(b[3]-b[1]) < small_area
    small_gt = sum((b[2]-b[0])*(b[3]-b[1]) < small_area for b,_,_ in gt)
    return np.array([tp, len(predictions)-tp, len(gt)-tp, small_tp, small_gt])


def benchmark(model, cfg, truth, out, name):
    count = 0
    inference_time = elapsed_total = 0.
    totals = np.zeros(5, dtype=int)
    cutoff = cfg.get("confidence", .35)
    overlap = cfg.get("evaluation_iou", .5)
    if not 0 < overlap <= 1:
        raise ValueError("evaluation_iou must be in (0,1]")
    # An allowlist keeps classes and labels consistent across all models.
    classes = set(cfg["evaluation_classes"])
    start = perf_counter()
    for i,(image,_) in enumerate(frames(cfg["clip"])):
        if i == 0:
            model.predict(image, cutoff)  # warm-up excluded
            start = perf_counter()
        pred, duration = model.predict(image, cutoff)
        pred = [p for p in pred if p[2] in classes]
        vis = boxes_overlay(image, pred)
        elapsed_total += perf_counter()-start
        if i == 0:
            save(out/f"{name}_first_frame.png", vis)
        if i in truth:
            gt = truth[i]
            if any(c not in classes or tuple(b) != clipped(b,image) for b,_,c in gt):
                raise ValueError(f"Invalid clip annotation at frame {i}")
            totals += match_counts(pred, gt, overlap, cfg.get("small_area_px", 1024))
        count += 1
        inference_time += duration
        start = perf_counter()
    if not count:
        raise ValueError("No benchmark frames")
    tp, fp, fn, stp, sgt = totals
    return dict(model=name, frames=count, disk_MB=model.bytes/1e6,
                forward_ms=1000*inference_time/count, pipeline_fps=count/elapsed_total,
                precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,
                small_recall=stp/sgt if sgt else None)


def angle(a,b,c):
    u,v = np.asarray(a)-b, np.asarray(c)-b
    norm = np.linalg.norm(u)*np.linalg.norm(v)
    if norm == 0:
        return None
    return np.degrees(np.arccos(np.clip(np.dot(u,v)/norm,-1,1)))


def pose_overlay(img, model, person_cutoff=.7, keypoint_cutoff=2.0):
    result,_ = model.forward(img)
    links = [(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),
             (11,13),(13,15),(12,14),(14,16)]
    vis = img.copy()
    for points, raw_scores, person in zip(result["keypoints"].numpy(),
                                         result["keypoints_scores"].numpy(),
                                         result["scores"].numpy()):
        if person < person_cutoff:
            continue
        xy = np.rint(points[:,:2]).astype(int)
        keep = raw_scores >= keypoint_cutoff  # model scores, not calibrated probabilities
        for x,y in xy[keep]:
            cv.circle(vis,(x,y),3,(0,255,255),-1)
        for a,b in links:
            if keep[a] and keep[b]:
                cv.line(vis,tuple(xy[a]),tuple(xy[b]),(255,180,0),2)
        if all(keep[i] for i in (5,7,9)):
            degrees = angle(xy[5],xy[7],xy[9])
            if degrees is not None:
                cv.putText(vis,f"{degrees:.0f} deg",tuple(xy[7]),cv.FONT_HERSHEY_SIMPLEX,
                           .5,(255,255,255),1)
    return vis


def live(cfg, out, yolo):
    pose = TorchDetector("pose", cfg["pose"])
    source = cfg.get("live_source", 0)
    limit = cfg.get("live_frames", 0)
    captured = frames(source)
    try:
        for i,(image,_) in enumerate(captured):
            poses = pose_overlay(image, pose, keypoint_cutoff=cfg.get("keypoint_score", 2.0))
            det,_ = yolo.predict(image, cfg.get("confidence", .35))
            combined = boxes_overlay(poses, det)
            if i == 0:
                save(out/"pose_and_assets.png", combined)
            if cfg.get("show_live", True):
                cv.imshow("Assets and pose",combined)
                if cv.waitKey(1) & 0xFF == ord("q"):
                    break
            if limit and i+1 >= limit:
                break
    finally:
        captured.close()
        if cfg.get("show_live", True):
            cv.destroyAllWindows()


def main(cfg,out):
    a,b = (0,0,10,10),(5,0,15,10)
    print("IoU:", iou(a,b), "NMS:", nms([(a,.91,"item"),(b,.82,"item")], .3))
    print("Unletterboxed:", unletterbox([100,90,150,140],.5,0,40))
    audit_dataset(cfg,out)
    truth = read_annotations(cfg["clip_annotations"], "frame")
    for index in cfg.get("empty_labeled_frames", []):
        truth.setdefault(index, [])
    models = [("yolo", DarknetYolo(cfg["yolo"])),
              ("ssd",TorchDetector("ssd",cfg["ssd"])),
              ("retinanet",TorchDetector("retinanet",cfg["retinanet"]))]
    rows = [benchmark(model,cfg,truth,out,name) for name,model in models]
    with (out/"benchmark.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    live(cfg,out,models[0][1])


if __name__ == "__main__":
    main(*setup())
