"""Q2. Classical vision workstation inspection."""
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pywt

from common import cv, np, load, save, setup, u8, write_video


def gray(image):
    return cv.cvtColor(image, cv.COLOR_BGR2GRAY)


# (a) Retain the signs of the derivatives before forming magnitude.
def features(img, out):
    g = gray(img)
    smooth = cv.GaussianBlur(g, (5, 5), 0)
    gx = cv.Sobel(smooth, cv.CV_32F, 1, 0)
    gy = cv.Sobel(smooth, cv.CV_32F, 0, 1)
    mag, direction = cv.cartToPolar(gx, gy, angleInDegrees=True)
    for name, response in (("gx", gx), ("gy", gy), ("magnitude", mag)):
        np.save(out/f"{name}.npy", response)
        save(out/f"{name}.png", u8(cv.normalize(response, None, 0, 255, cv.NORM_MINMAX)))
    np.save(out/"direction.npy", direction)
    k = np.float32([[-1, 0, 1]]*3)
    np.save(out/"correlation.npy", cv.filter2D(g, cv.CV_32F, k))
    np.save(out/"convolution.npy", cv.filter2D(g, cv.CV_32F, cv.flip(k, -1)))
    patch = cv.resize(g, (64, 128))
    hog = cv.HOGDescriptor((64, 128), (16, 16), (8, 8), (8, 8), 9).compute(patch)
    center = patch[1:-1, 1:-1]
    lbp = np.zeros_like(center)
    for bit, (y, x) in enumerate([(0,0),(0,1),(0,2),(1,2),(2,2),(2,1),(2,0),(1,0)]):
        nbr = patch[y:y+126, x:x+62]
        lbp |= (nbr >= center).astype(np.uint8) << bit
    edge = cv.Canny(smooth, 50, 150)
    edge_hist, _ = np.histogram(direction[edge > 0] % 180, bins=9, range=(0, 180))
    color_hist = [cv.calcHist([img], [c], None, [32], [0, 256]).ravel() for c in range(3)]
    np.savez(out/"features.npz", hog=hog, lbp=np.bincount(lbp.ravel(), minlength=256),
             color=color_hist, edge_direction=edge_hist)
    print("Valid stride-two output:", (9-3)//2+1, (11-3)//2+1)
    print("Gx responds to vertical edges. HOG: shape. LBP: texture. BGR histogram: color.")


# (b) Segmentation. Seed similarity uses the original seed intensity.
def grow(g, seed, tolerance):
    x, y = seed
    h, w = g.shape
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError("Seed lies outside image")
    ref = int(g[y, x])
    mask = np.zeros_like(g)
    mask[y, x] = 255
    queue = deque([(x, y)])
    while queue:
        x, y = queue.popleft()
        for nx, ny in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):
            if 0 <= nx < w and 0 <= ny < h and mask[ny, nx] == 0:
                if abs(int(g[ny, nx])-ref) <= tolerance:
                    mask[ny, nx] = 255
                    queue.append((nx, ny))
    return mask


def watershed(image, fraction, invert=False):
    kind = cv.THRESH_BINARY_INV if invert else cv.THRESH_BINARY
    mask = cv.threshold(gray(image), 0, 255, kind | cv.THRESH_OTSU)[1]
    se = np.ones((3, 3), dtype=np.uint8)
    clean = cv.morphologyEx(mask, cv.MORPH_OPEN, se)
    if not clean.any() or clean.all():
        raise ValueError("Check coin polarity and foreground mask")
    possible = cv.dilate(clean, se, iterations=3)
    distance = cv.distanceTransform(clean, cv.DIST_L2, 5)
    sure = np.uint8(distance > fraction*distance.max())*255
    n, markers = cv.connectedComponents(sure)
    markers += 1
    markers[cv.subtract(possible, sure) != 0] = 0
    cv.watershed(image, markers)
    display = image.copy()
    display[markers == -1] = (0, 0, 255)
    return n-1, int(np.count_nonzero(np.unique(markers) > 1)), display, sure, distance


def segment(cfg, out, tray, coins):
    doc = load(cfg["label"], gray=True)
    for t in (80, 127, 180):
        save(out/f"global_{t}.png", cv.threshold(doc, t, 255, cv.THRESH_BINARY)[1])
    for label, algo in (("mean", cv.ADAPTIVE_THRESH_MEAN_C),
                        ("gaussian", cv.ADAPTIVE_THRESH_GAUSSIAN_C)):
        for block, c in ((15, 3), (31, 7)):
            mask = cv.adaptiveThreshold(doc, 255, algo, cv.THRESH_BINARY, block, c)
            save(out/f"adaptive_{label}_{block}_{c}.png", mask)
    for i, path in enumerate(cfg["bright_parts"]):
        t, mask = cv.threshold(load(path, True), 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
        print(f"Part {i}: Otsu {t}")
        save(out/f"otsu_{i}.png", mask)
    hsv = cv.cvtColor(tray, cv.COLOR_BGR2HSV)
    red = cv.inRange(hsv, (0,80,50), (10,255,255)) | cv.inRange(hsv, (170,80,50), (179,255,255))
    blue = cv.inRange(hsv, (95,80,50), (130,255,255))
    save(out/"red.png", red)
    save(out/"blue.png", blue)
    region = load(cfg["region"], True)
    for tolerance in (8, 25):
        save(out/f"grow_{tolerance}.png", grow(region, cfg["seed"], tolerance))
    part = cv.GaussianBlur(load(cfg["bright_parts"][0], True), (5,5), 0)
    for low, high in ((30, 90), (80, 180)):
        save(out/f"canny_{low}_{high}.png", cv.Canny(part, low, high))
    for fraction in (.35, .5, .7):
        markers, regions, vis, sure, distance = watershed(coins, fraction, cfg.get("dark_coins", False))
        print(f"Watershed fraction {fraction}: {markers} seeds, {regions} regions")
        save(out/f"watershed_{fraction}.png", vis)
        save(out/f"markers_{fraction}.png", sure)
    save(out/"distance.png", u8(cv.normalize(distance, None, 0, 255, cv.NORM_MINMAX)))
    pixels = tray.reshape(-1, 3).astype(np.float32)
    term = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 50, .2)
    _, labels, centers = cv.kmeans(pixels, cfg.get("k", 3), None, term, 5, cv.KMEANS_PP_CENTERS)
    save(out/"kmeans.png", u8(centers)[labels.ravel()].reshape(tray.shape))
    mask = cv.threshold(gray(tray), 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)[1]
    save(out/"tray_otsu.png", mask)
    save(out/"tray_edges.png", cv.Canny(gray(tray), 50, 150))


# (c) Restrict Hough lines to the monitor ROI and plausible orientations.
def hough(img, coins, roi, out):
    x,y,w,h = roi
    crop = gray(img)[y:y+h, x:x+w]
    edge = cv.Canny(cv.GaussianBlur(crop, (5,5), 0), 50, 150)
    lines = cv.HoughLinesP(edge, 1, np.pi/180, 35, minLineLength=max(15, min(w,h)//4), maxLineGap=12)
    display = img.copy()
    if lines is not None:
        for x1,y1,x2,y2 in lines.reshape(-1,4):
            angle = abs(np.degrees(np.arctan2(y2-y1, x2-x1))) % 90
            if min(angle, 90-angle) < 15:
                cv.line(display, (x+x1,y+y1), (x+x2,y+y2), (0,255,0), 2)
    save(out/"hough_monitor.png", display)
    circles = cv.HoughCircles(cv.medianBlur(gray(coins), 5), cv.HOUGH_GRADIENT, 1.2, 20,
                              param1=100, param2=25, minRadius=5)
    display = coins.copy()
    if circles is not None:
        for cx,cy,r in np.rint(circles[0]).astype(int):
            cv.circle(display, (cx,cy), r, (0,255,0), 2)
    print("Hough coin count:", 0 if circles is None else len(circles[0]))
    save(out/"hough_coins.png", display)


class SiftReference:
    def __init__(self, image):
        self.image = image
        self.sift = cv.SIFT_create()
        self.kp, self.desc = self.sift.detectAndCompute(gray(image), None)

    def match(self, image):
        kp, desc = self.sift.detectAndCompute(gray(image), None)
        if self.desc is None or desc is None or len(desc) < 2:
            return None, None
        pairs = cv.BFMatcher(cv.NORM_L2).knnMatch(self.desc, desc, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < .75*p[1].distance]
        if len(good) < 4:
            return None, None
        a = np.float32([self.kp[m.queryIdx].pt for m in good])
        b = np.float32([kp[m.trainIdx].pt for m in good])
        H, inliers = cv.findHomography(a, b, cv.RANSAC, 4)
        if H is None or inliers is None or inliers.sum() < 4:
            return None, None
        matches = cv.drawMatches(self.image, self.kp, image, kp, good, None,
                                 matchesMask=inliers.ravel().tolist(), flags=2)
        return H, matches


def corners(image):
    h, w = image.shape[:2]
    return np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])


def panorama(source, target, H):
    projected = cv.perspectiveTransform(corners(source)[None], H)[0]
    if not np.isfinite(projected).all():
        raise ValueError("Invalid projected corners")
    points = np.vstack([projected, corners(target)])
    lo, hi = np.floor(points.min(0)).astype(int), np.ceil(points.max(0)).astype(int)
    w, h = hi-lo+1
    if w*h > 30_000_000:
        raise ValueError("Panorama canvas too large. Check homography")
    shift = np.array([[1,0,-lo[0]],[0,1,-lo[1]],[0,0,1]], dtype=float)
    canvas = cv.warpPerspective(source, shift@H, (w,h))
    th, tw = target.shape[:2]
    canvas[-lo[1]:-lo[1]+th, -lo[0]:-lo[0]+tw] = target
    return canvas


def wavelets(path, out):
    signal = np.loadtxt(path, delimiter=",", ndmin=1)
    if signal.ndim != 1 or len(signal) < 8 or not np.isfinite(signal).all():
        raise ValueError("Use a finite one-column numeric CSV with at least 8 samples")
    coeff = pywt.wavedec(signal, "db2", level=min(3, pywt.dwt_max_level(len(signal), 4)))
    detail = coeff[-1]
    sigma = np.median(np.abs(detail-np.median(detail)))/.6745
    cutoff = sigma*np.sqrt(2*np.log(len(signal)))
    denoised = pywt.waverec([coeff[0], *[pywt.threshold(c, cutoff, mode="soft")
                                        if cutoff > 0 else c for c in coeff[1:]]], "db2")[:len(signal)]
    residual = signal-denoised
    med = np.median(residual)
    spread = 1.4826*np.median(np.abs(residual-med))
    anomaly = np.flatnonzero(np.abs(residual-med) > max(3*spread, 1e-9))
    fig, ax = plt.subplots(2,1)
    ax[0].plot(signal, label="raw")
    ax[0].plot(denoised, label="denoised")
    ax[0].legend()
    ax[1].plot(residual)
    ax[1].scatter(anomaly, residual[anomaly], color="red")
    fig.savefig(out/"wavelets.png")
    plt.close(fig)
    np.savetxt(out/"anomaly_indices.csv", anomaly, fmt="%d")


def video_processor(ref, baseline, roi):
    x,y,w,h = roi
    base = cv.GaussianBlur(gray(baseline)[y:y+h, x:x+w], (5,5), 0)

    def process(frame):
        H, _ = ref.match(frame)
        dst = frame.copy()
        if H is not None:
            p = cv.perspectiveTransform(corners(ref.image)[None], H)[0]
            if np.isfinite(p).all() and np.abs(p).max() < 1e6:
                cv.polylines(dst, [np.rint(p).astype(np.int32)], True, (0,255,0), 2)
        crop = cv.GaussianBlur(gray(frame)[y:y+h, x:x+w], (5,5), 0)
        diff = cv.absdiff(crop, base)
        changed = cv.dilate(cv.threshold(diff, 30, 255, cv.THRESH_BINARY)[1], np.ones((3,3), np.uint8))
        edges = cv.Canny(crop, 50, 150)
        dst[y:y+h, x:x+w][(changed > 0) & (edges > 0)] = (0,0,255)
        return dst
    return process


# (d) Pair known board coordinates with subpixel image corners.
def calibrate(paths, pattern, square_size):
    cols, rows = pattern
    grid = np.zeros((cols*rows,3), np.float32)
    grid[:,:2] = np.mgrid[:cols,:rows].T.reshape(-1,2)*square_size
    world, observed = [], []
    size = None
    for path in paths:
        g = load(path, True)
        if size is not None and size != g.shape[::-1]:
            raise ValueError("Calibration images must share a resolution")
        size = g.shape[::-1]
        found, pts = cv.findChessboardCorners(g, tuple(pattern))
        if found:
            cv.cornerSubPix(g, pts, (11,11), (-1,-1),
                            (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 30, .001))
            world.append(grid.copy())
            observed.append(pts)
    if len(world) < 3:
        raise ValueError("Supply several diverse detectable board views (at least three)")
    rms, K, d, rv, tv = cv.calibrateCamera(world, observed, size, None, None)
    errors = []
    for obj, img, r, t in zip(world, observed, rv, tv):
        projected, _ = cv.projectPoints(obj, r, t, K, d)
        errors.append(np.sqrt(np.mean(np.sum((projected-img)**2, axis=2))))
    return rms, K, d, errors, size


def main(cfg, out):
    img, tray, coins = (load(cfg[key]) for key in ("workstation","tray","coins"))
    features(img, out)
    segment(cfg, out, tray, coins)
    hough(img, coins, cfg["monitor_roi"], out)
    ref = SiftReference(load(cfg["reference"]))
    a,b = (load(path) for path in cfg["panorama_views"])
    H, matches = SiftReference(a).match(b)
    if H is None:
        print("Panorama skipped: no reliable homography")
    else:
        save(out/"panorama_inliers.png", matches)
        save(out/"panorama.png", panorama(a,b,H))
    sample = load(cfg["asset_frame"])
    _, matches = ref.match(sample)
    if matches is not None:
        save(out/"asset_inliers.png", matches)
    write_video(cfg["video"], out/"asset_video.mp4",
                video_processor(ref, load(cfg["baseline"]), cfg["security_roi"]))
    wavelets(cfg["signal_csv"], out)
    rms,K,d,errors,size = calibrate(sorted(Path(cfg["board_folder"]).glob(cfg.get("board_glob","*.jpg"))),
                                    cfg["pattern"], cfg["square_size"])
    if img.shape[1::-1] != size:
        raise ValueError("Workstation image must match the calibration resolution")
    np.savez(out/"calibration.npz", K=K, distortion=d, rms=rms, per_view_rms=errors)
    print("Intrinsics:", K, "distortion:", d, "reprojection RMS:", rms, errors)
    save(out/"undistorted.png", cv.undistort(img,K,d))
    if tray.shape[1::-1] != size:
        raise ValueError("Tray image must match calibration resolution")
    undistorted = cv.undistort(tray,K,d)
    pts = cv.undistortPoints(np.float32(cfg["tray_corners"]).reshape(-1,1,2), K,d,P=K).reshape(4,2)
    w,h = cfg["tray_size"]
    H = cv.getPerspectiveTransform(pts, np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]))
    save(out/"rectified_tray.png", cv.warpPerspective(undistorted,H,(w,h)))
    print("Ideal projection:", 800*2/4+320, 800*1/4+240)


if __name__ == "__main__":
    main(*setup())
