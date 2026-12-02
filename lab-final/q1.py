"""Q1. Offline enhancement and registration."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import cv, np, load, save, setup, u8, write_video


# (a) Manage inputs, inspect color and compare an ROI.
class ImageJobManager:
    def __init__(self):
        self.jobs = {}

    def add(self, job_id, path, kind):
        if job_id in self.jobs:
            raise ValueError(f"Duplicate ID: {job_id}")
        self.jobs[job_id] = {"path": path, "type": kind, "status": "pending"}

    def remove(self, job_id):
        if job_id not in self.jobs:
            raise KeyError(f"Unknown ID: {job_id}")
        return self.jobs.pop(job_id)

    def list_jobs(self):
        return {key: value.copy() for key, value in self.jobs.items()}


def grid(path, images):
    fig, axes = plt.subplots(1, len(images), figsize=(4 * len(images), 4), squeeze=False)
    for ax, (label, image) in zip(axes.flat, images.items()):
        color = image.ndim == 3
        ax.imshow(cv.cvtColor(image, cv.COLOR_BGR2RGB) if color else image,
                  cmap=None if color else "gray", vmin=None if color else 0,
                  vmax=None if color else 255)
        ax.set_title(label)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# (b) Build mappings once, then look up the output for each input pixel.
def enhancements(gray):
    r = np.arange(256, dtype=float)
    tables = {"log": 255*np.log1p(r)/np.log(256), "gamma": 255*(r/255)**0.5,
              "piecewise": np.interp(r, [0, 50, 150, 255], [0, 20, 220, 255])}
    result = {name: cv.LUT(gray, u8(table)) for name, table in tables.items()}
    return {"original": gray, **result, "equalized": cv.equalizeHist(gray)}


def color_preview(gray):
    heat = cv.applyColorMap(gray, cv.COLORMAP_JET)
    return u8(heat.astype(float) * [1.08, 1.0, 0.92])  # B, G, R preview gains


def equalization_numerical():
    counts = np.array([2, 2, 4])
    cdf = counts.cumsum()
    return cdf, u8(255*(cdf-cdf[0])/(cdf[-1]-cdf[0]))


# (c) Geometry with column vectors. OpenCV warp matrices use x,y coordinates.
def transforms(angle_deg, tx, ty, scale=1.0, shear=0.2):
    theta = np.deg2rad(angle_deg)
    c, s = np.cos(theta), np.sin(theta)
    rotation = np.array([[c, -s], [s, c]])
    scaling = np.diag([2., 3.])
    x_shear = np.array([[1., shear], [0., 1.]])
    rigid = np.eye(3)
    rigid[:2, :2], rigid[:2, 2] = rotation, [tx, ty]
    similarity = rigid.copy()
    similarity[:2, :2] *= scale
    return scaling, rotation, x_shear, rigid, similarity


def affine(src, dst):
    return cv.getAffineTransform(np.float32(src), np.float32(dst))


def homography(src, dst):
    source, target = np.float32(src), np.float32(dst)
    if len(source) != len(target) or len(source) < 4:
        raise ValueError("Supply at least four matching pairs")
    H, _ = cv.findHomography(source, target, cv.RANSAC if len(source) > 4 else 0)
    if H is None:
        raise ValueError("Degenerate correspondences")
    return H


def rectify(image, corners, size):
    w, h = size
    dst = [(0, 0), (w-1, 0), (w-1, h-1), (0, h-1)]
    return cv.warpPerspective(image, homography(corners, dst), (w, h))


def registered_blend(source, target, H):
    h, w = target.shape[:2]
    aligned = cv.warpPerspective(source, H, (w, h))
    support = cv.warpPerspective(np.full(source.shape[:2], 255, np.uint8),
                                 H, (w, h), flags=cv.INTER_NEAREST)
    a = cv.equalizeHist(cv.cvtColor(source, cv.COLOR_BGR2GRAY))
    b = cv.equalizeHist(cv.cvtColor(target, cv.COLOR_BGR2GRAY))
    a = cv.warpPerspective(a, H, (w, h))
    fused = np.where(support > 0, cv.addWeighted(a, .65, b, .35, 0), b)
    return aligned, fused


# (d) Masks, overlay and a video comparison.
def composite(foreground, background):
    h, w = background.shape[:2]
    foreground = cv.resize(foreground, (w, h))
    mask = np.zeros((h, w), np.uint8)
    cv.circle(mask, (w//2, h//2), min(w, h)//4, 255, -1)
    fg = cv.bitwise_and(foreground, foreground, mask=mask)
    bg = cv.bitwise_and(background, background, mask=cv.bitwise_not(mask))
    result = cv.bitwise_or(fg, bg)
    top = int(.8*h)
    band = result[top:]
    blue = np.full_like(band, (150, 50, 0))
    result[top:] = cv.addWeighted(band, .55, blue, .45, 0)
    cv.putText(result, "Registered images", (5, max(12, h-8)),
               cv.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv.LINE_AA)
    return result


def video_frame(frame):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    eq = cv.equalizeHist(gray)
    preview = color_preview(enhancements(eq)["gamma"])
    return np.hstack((frame, preview))


def main(cfg, out):
    jobs = ImageJobManager()
    for key in ("color", "gray", "scan_source", "scan_target", "video"):
        jobs.add(key, cfg[key], "video" if key == "video" else "image")
    color, gray = load(cfg["color"]), load(cfg["gray"], gray=True)
    jobs.jobs["color"]["status"] = jobs.jobs["gray"]["status"] = "loaded"
    print(jobs.list_jobs(), color.shape)
    x, y, w, h = cfg["roi"]
    if not (0 <= x < x+w <= color.shape[1] and 0 <= y < y+h <= color.shape[0]):
        raise ValueError("ROI must fit within the color image")
    blurred = cv.GaussianBlur(color, (25, 25), 0)
    grid(out/"roi.png", {"original": color[y:y+h, x:x+w],
                         "blurred": blurred[y:y+h, x:x+w]})
    grid(out/"color.png", {"RGB display": color})
    print("BGR mean/std:", color.mean((0, 1)), color.std((0, 1)))

    variants = enhancements(gray)
    grid(out/"enhancements.png", variants)
    fig, ax = plt.subplots()
    for label, image in variants.items():
        ax.plot(np.bincount(image.ravel(), minlength=256), label=label)
    ax.legend()
    ax.set(xlabel="Intensity", ylabel="Pixels")
    fig.savefig(out/"histograms.png")
    plt.close(fig)
    save(out/"high_mask.png", cv.threshold(gray, 200, 255, cv.THRESH_BINARY)[1])
    save(out/"heatmap.png", color_preview(variants["equalized"]))
    print("Piecewise at 100 = 120. CDF counts and mapping:", equalization_numerical())

    source, target = load(cfg["scan_source"]), load(cfg["scan_target"])
    scaling, rotation, shear, rigid, similar = transforms(20, 5, -1, .8)
    S = np.eye(3)
    S[:2, :2], S[:2, 2] = scaling, [5, -1]
    print("Scale, rotation, shear:", scaling, rotation, shear)
    print("Scale then translate:", S, S @ [2, 3, 1])
    print("Rigid / similarity:", rigid, similar)
    size = target.shape[1::-1]
    for name, matrix in (("rigid", rigid[:2]), ("similarity", similar[:2]),
                         ("affine", affine(cfg["affine_src"], cfg["affine_dst"]))):
        save(out/f"{name}.png", cv.warpAffine(source, matrix, size))
    sheet = rectify(source, cfg["corners"], tuple(cfg["rectified_size"]))
    save(out/"rectified.png", sheet)
    H = homography(cfg["match_src"], cfg["match_dst"])
    aligned, fused = registered_blend(source, target, H)
    grid(out/"registration.png", {"source": source, "target": target,
                                  "aligned": aligned, "fused": fused})
    save(out/"composite.png", composite(aligned, target))
    g = cv.cvtColor(sheet, cv.COLOR_BGR2GRAY)
    fixed = cv.threshold(g, 127, 255, cv.THRESH_BINARY)[1]
    local = cv.adaptiveThreshold(g, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv.THRESH_BINARY, 31, 5)
    grid(out/"thresholds.png", {"global": fixed, "adaptive": local})
    h, w = local.shape
    R = cv.getRotationMatrix2D((w/2, h/2), 45, .8)
    # Expand the canvas so even a wide document fits after rotation.
    nw = int(np.ceil(abs(R[0, 0])*w + abs(R[0, 1])*h))
    nh = int(np.ceil(abs(R[1, 0])*w + abs(R[1, 1])*h))
    R[:, 2] += [(nw-w)/2, (nh-h)/2]
    save(out/"rotated_mask.png", cv.warpAffine(local, R, (nw, nh), flags=cv.INTER_NEAREST))
    write_video(cfg["video"], out/"video_comparison.mp4", video_frame)


if __name__ == "__main__":
    main(*setup())
