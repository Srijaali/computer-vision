# COMPUTER VISION LAB FINAL — COPY-AND-PASTE SNIPPETS
# Search for "Lab 01" through "Lab 09", or a topic such as "translation".
# Run the first cell once. Copy/run the relevant cells only. Each "# %%"
# starts a new cell in editors that support Python cells. This is a
# reference sheet, so running the entire file expects all sample inputs.
# EDIT marks typical values or file paths to replace with exam inputs.

# %% RUN FIRST | Imports and safe image loading
# Python 3.12 / OpenCV 4.12 / NumPy 2.2 examples.
# Run this cell, then run only the cell(s) you need.
# In a notebook, copy this setup and your chosen blocks into separate cells.
# Paths are relative to your current working directory.
import cv2 as cv
import numpy as np
from pathlib import Path

def read_image(path, gray=False):
    mode = cv.IMREAD_GRAYSCALE if gray else cv.IMREAD_COLOR
    image = cv.imread(str(path), mode)
    if image is None:
        raise FileNotFoundError(f"Check this image path: {path}")
    return image

def save_image(path, image):
    if not cv.imwrite(str(path), image):
        raise OSError(f"Could not write: {path}")

def u8(values):
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


# %% Lab 01 | Image I/O, ROIs and masks
# EDIT: use an image at least 130 px wide and 80 px tall for the sample ROI.
img = read_image("input.jpg")
g = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)
h, w = g.shape
b, green, r = cv.split(img)
merged = cv.merge((b, green, r))
pixel = img[10, 20]                           # y, x
# EDIT: rows y1:y2, then columns x1:x2.
roi = img[20:80, 30:130].copy()                 # y1:y2, x1:x2
small = cv.resize(img, (max(1, w//2), max(1, h//2)),
                   interpolation=cv.INTER_AREA)
bigger = cv.resize(img, None, fx=2, fy=2, interpolation=cv.INTER_LINEAR)
flip = cv.flip(img, 1)                          # horizontal
blur = cv.GaussianBlur(img, (5, 5), 0)
median = cv.medianBlur(img, 5)
box_blur = cv.blur(img, (5, 5))
_, mask = cv.threshold(g, 127, 255, cv.THRESH_BINARY)
foreground = cv.bitwise_and(img, img, mask=mask)
layer = img.copy()
cv.rectangle(layer, (30, 20), (129, 79), (0, 255, 0), 2)
cv.putText(layer, "ROI", (30, 18), cv.FONT_HERSHEY_SIMPLEX,
           0.6, (255, 255, 255), 1, cv.LINE_AA)
blend = cv.addWeighted(img, 0.7, layer, 0.3, 0)
if not cv.imwrite("result.png", blend):
    raise OSError("Could not write result.png")

bright = u8(1.2 * img.astype(np.float32) + 25)
negative = cv.bitwise_not(g)
pixels = img.reshape(-1, 3)
channel_means = pixels.mean(axis=0)
# Optional GUI. Uncomment on a desktop with GUI-enabled OpenCV.
# cv.imshow("Result", blend)
# cv.waitKey(0)
# cv.destroyAllWindows()

# Optional Matplotlib. RGB for color; cmap="gray" for grayscale.
# import matplotlib.pyplot as plt
# fig, axes = plt.subplots(1, 2)
# axes[0].imshow(rgb)
# axes[1].imshow(g, cmap="gray", vmin=0, vmax=255)
# plt.show()


# %% Lab 02 | Point transforms and histogram processing
# EDIT: point to the image for THIS question.
img = read_image("input.jpg")
g = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
h, w = g.shape

levels = np.arange(256, dtype=np.float64)

def remap_gray(gray, mapping):
    return cv.LUT(gray, u8(mapping))

logged = remap_gray(g, 255*np.log1p(levels)/np.log(256))
gamma = 0.5  # EDIT: direct exponent; <1 brightens midtones, >1 darkens.
power = remap_gray(g, 255*(levels/255)**gamma)
# Input breakpoints must be strictly increasing.
stretched = remap_gray(g, np.interp(levels, [0, 50, 150, 255],
                                            [0, 20, 220, 255]))
band = cv.inRange(g, 70, 140)                  # inclusive limits
highlight = np.where(band > 0, 255, g).astype(np.uint8)
hist = cv.calcHist([g], [0], None, [256], [0, 256]).ravel()
blue_hist = cv.calcHist([img], [0], None, [256], [0, 256])
masked_hist = cv.calcHist([g], [0], band, [256], [0, 256])
prob = hist / hist.sum()
cdf_prob = prob.cumsum()
eq = cv.equalizeHist(g)
clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
local_eq = clahe.apply(g)

def equalize_by_cdf(gray):
    counts = np.bincount(gray.ravel(), minlength=256)
    cdf = counts.cumsum()
    first = cdf[np.flatnonzero(counts)[0]]        # nonempty input
    if first == gray.size:
        return gray.copy()
    lut = u8(255.0*(cdf-first)/(gray.size-first))
    return cv.LUT(gray, lut)

def stretch_min_max(gray):
    lo, hi = int(gray.min()), int(gray.max())
    if lo == hi:
        return gray.copy()
    return u8(255.0*(gray.astype(np.float32)-lo)/(hi-lo))

ycc = cv.cvtColor(img, cv.COLOR_BGR2YCrCb)
ycc[:, :, 0] = cv.equalizeHist(ycc[:, :, 0])
color_eq = cv.cvtColor(ycc, cv.COLOR_YCrCb2BGR)

# Use high=256 for histogram bins. The upper range edge is excluded.
# Cast before adding or subtracting uint8 arrays. Convert after clipping.
heatmap = cv.applyColorMap(eq, cv.COLORMAP_JET)
balanced_preview = u8(heatmap.astype(float)*[1.08, 1.0, .92])  # EDIT: B,G,R gains.
save_image("gamma.png", power)
# Optional histogram display:
# import matplotlib.pyplot as plt
# plt.plot(hist)
# plt.show()


# %% Lab 03 | Geometric transformations
# EDIT: point to the image for THIS question.
img = read_image("input.jpg")
g = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
h, w = g.shape

# EDIT: positive dx moves right; positive dy moves down.
dx, dy = 20, -10
M = np.float32([[1, 0, dx], [0, 1, dy]])
shift = cv.warpAffine(img, M, (w, h))
S = np.float32([[1, 0.25, 0], [0, 1, 0]])
sheared = cv.warpAffine(img, S, (w + int(np.ceil(h*0.25)), h))
angle_deg, scale = 35, 1.0  # EDIT: degrees and uniform scale.
R = cv.getRotationMatrix2D((w/2, h/2), angle_deg, scale)
mask = cv.threshold(g, 127, 255, cv.THRESH_BINARY)[1]
rotated = cv.warpAffine(img, R, (w, h))
rotated_mask = cv.warpAffine(mask, R, (w, h), flags=cv.INTER_NEAREST)

def rotate_expand(image, angle):
    h, w = image.shape[:2]
    m = cv.getRotationMatrix2D((w/2, h/2), angle, 1)
    c, s = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(np.ceil(w*c + h*s)), int(np.ceil(w*s + h*c))
    m[0, 2] += (nw-w)/2
    m[1, 2] += (nh-h)/2
    return cv.warpAffine(image, m, (nw, nh))

def warp_triangle(image, src, dst, size):
    m = cv.getAffineTransform(np.float32(src), np.float32(dst))
    return cv.warpAffine(image, m, size)

def rectify(image, corners, width, height):
    # corners in top-left, top-right, bottom-right, bottom-left order.
    dst = np.float32([[0, 0], [width-1, 0],
                      [width-1, height-1], [0, height-1]])
    H = cv.getPerspectiveTransform(np.float32(corners), dst)
    rectified = cv.warpPerspective(image, H, (width, height))
    return rectified, H

def map_points(H, points):
    xy = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    return cv.perspectiveTransform(xy, H).reshape(-1, 2)

# Compose affine transforms in homogeneous coordinates.
M3 = np.vstack((M, [0, 0, 1]))
R3 = np.vstack((R, [0, 0, 1]))
total = (M3 @ R3)[:2]                         # rotate, then translate
combined = cv.warpAffine(img, total, (w, h))
# EDIT: replace with three noncollinear source/destination pairs.
# affine_img = warp_triangle(img, [(10,10),(90,10),(10,70)],
#                            [(20,15),(95,10),(30,75)], (w,h))
# EDIT: enter the four photographed corners and output width/height.
# rectified, H = rectify(img, [(20,20),(180,35),(165,130),(10,120)], 180, 120)
save_image("translated.png", shift)


# %% Lab 04 | Filtering, convolution and edges
# EDIT: point to the image for THIS question.
img = read_image("input.jpg")
g = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
h, w = g.shape

kernel = np.float32([[1, 0, -1], [2, 0, -2], [1, 0, -1]])
corr = cv.filter2D(g, cv.CV_32F, kernel)
conv = cv.filter2D(g, cv.CV_32F, cv.flip(kernel, -1))
smooth = cv.GaussianBlur(g, (5, 5), 0)
gx = cv.Sobel(smooth, cv.CV_32F, 1, 0, ksize=3)
gy = cv.Sobel(smooth, cv.CV_32F, 0, 1, ksize=3)
mag, angle = cv.cartToPolar(gx, gy, angleInDegrees=True)
mag_view = cv.normalize(mag, None, 0, 255, cv.NORM_MINMAX)
mag_view = u8(mag_view)
lap = cv.Laplacian(smooth, cv.CV_32F, ksize=3)
lap_view = cv.convertScaleAbs(lap)
# Mark pixels near a local sign change, with a response-gap threshold.
se = np.ones((3, 3), np.uint8)
low, high = cv.erode(lap, se), cv.dilate(lap, se)
zero_cross = np.uint8((low < 0) & (high > 0) & (high-low > 20)) * 255
edge = cv.Canny(smooth, 50, 150, L2gradient=True)  # EDIT low/high thresholds.
prewitt_x = np.float32([[-1, 0, 1]] * 3)
prewitt_y = prewitt_x.T.copy()
px = cv.filter2D(g, cv.CV_32F, prewitt_x)
py = cv.filter2D(g, cv.CV_32F, prewitt_y)
roberts_x = np.float32([[1, 0], [0, -1]])
roberts_y = np.float32([[0, 1], [-1, 0]])
rx = cv.filter2D(g, cv.CV_32F, roberts_x)
ry = cv.filter2D(g, cv.CV_32F, roberts_y)

def valid_conv(image, kernel, stride=1):
    kh, kw = kernel.shape
    ih, iw = image.shape
    if stride <= 0 or kh > ih or kw > iw:
        raise ValueError("Check kernel size and stride")
    result = np.empty((1+(ih-kh)//stride, 1+(iw-kw)//stride),
                      dtype=np.float32)
    flipped = kernel[::-1, ::-1].astype(np.float32)
    for i, y in enumerate(range(0, ih-kh+1, stride)):
        for j, x in enumerate(range(0, iw-kw+1, stride)):
            result[i, j] = np.sum(image[y:y+kh, x:x+kw] * flipped)
    return result
save_image("edges.png", edge)


# %% Lab 04 | HOG, LBP and gradient histograms
# EDIT: point to the image for THIS question.
img = read_image("input.jpg")
g = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
h, w = g.shape

# Gradient-direction histogram input.
gx = cv.Sobel(g, cv.CV_32F, 1, 0)
gy = cv.Sobel(g, cv.CV_32F, 0, 1)
mag, angle = cv.cartToPolar(gx, gy, angleInDegrees=True)
edge = cv.Canny(g, 50, 150)
lap = cv.Laplacian(g, cv.CV_32F)

hog = cv.HOGDescriptor((64, 128), (16, 16), (8, 8), (8, 8), 9)
window = cv.resize(g, (64, 128))
desc = hog.compute(window).ravel()
hist_bgr = [cv.calcHist([img], [i], None, [32], [0, 256])
            for i in range(3)]

def lbp8(gray):
    # Exclude outer border. Bits start at top-left, go clockwise.
    h, w = gray.shape
    center = gray[1:-1, 1:-1]
    code = np.zeros_like(center)
    offsets = [(0, 0), (0, 1), (0, 2), (1, 2),
                (2, 2), (2, 1), (2, 0), (1, 0)]
    for bit, (y, x) in enumerate(offsets):
        nbr = gray[y:y+h-2, x:x+w-2]
        code |= (nbr >= center).astype(np.uint8) << bit
    return code

lbp_image = lbp8(g)
lbp_counts = np.bincount(lbp_image.ravel(), minlength=256)

# angle, mag and edge come from the filtering page.
edge_directions, _ = np.histogram(angle[edge > 0] % 180,
                                  bins=9, range=(0, 180))
intensity_gradients, _ = np.histogram(mag, bins=16)
whole_image_orientation, _ = np.histogram(angle % 180,
                                          range=(0, 180), bins=9,
                                          weights=mag)
local_energy = cv.blur(lap**2, (7, 7))

def glcm_horizontal(gray, bins=16):
    q = gray.astype(np.int32) * bins // 256
    a, b = q[:, :-1], q[:, 1:]
    counts = np.bincount((a*bins + b).ravel(), minlength=bins*bins)
    p = counts.reshape(bins, bins) / counts.sum() # width >= 2
    d = np.arange(bins)[:, None] - np.arange(bins)[None, :]
    return np.sum(p*d*d), np.sum(p*p)             # contrast, ASM


# %% Lab 05 | Thresholds, HSV and morphology
# EDIT: point to the image for THIS question.
img = read_image("input.jpg")
g = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
h, w = g.shape

# EDIT cutoff (127). Use THRESH_BINARY_INV for dark foreground.
_, fixed = cv.threshold(g, 127, 255, cv.THRESH_BINARY)
t, otsu = cv.threshold(g, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
# EDIT: final arguments are odd block size and constant C.
adaptive = cv.adaptiveThreshold(g, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv.THRESH_BINARY, 11, 2)
hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
# EDIT HSV bounds for your target color. Red wraps around hue 0/179.
red1 = cv.inRange(hsv, (0, 80, 60), (10, 255, 255))
red2 = cv.inRange(hsv, (170, 80, 60), (179, 255, 255))
red_mask = cv.bitwise_or(red1, red2)
red_only = cv.bitwise_and(img, img, mask=red_mask)
se = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
opened = cv.morphologyEx(otsu, cv.MORPH_OPEN, se)
closed = cv.morphologyEx(opened, cv.MORPH_CLOSE, se)
eroded = cv.erode(otsu, se, iterations=1)
dilated = cv.dilate(otsu, se, iterations=1)
n, labels, stats, centers = cv.connectedComponentsWithStats(opened)
for label in range(1, n):                      # label 0: background
    x, y, bw, bh, area = stats[label]
    if area >= 25:
        cv.rectangle(img, (x, y), (x+bw-1, y+bh-1), (0, 255, 0), 1)

contours, hierarchy = cv.findContours(closed, cv.RETR_EXTERNAL,
                                       cv.CHAIN_APPROX_SIMPLE)
overlay = img.copy()
cv.drawContours(overlay, contours, -1, (0, 255, 0), 2)

def grow(gray, seed_xy, tolerance):
    h, w = gray.shape
    sx, sy = seed_xy
    ref = int(gray[sy, sx])                     # valid seed within image
    result = np.zeros_like(gray)
    result[sy, sx] = 255
    queue = [(sx, sy)]
    for x, y in queue:
        for nx, ny in [(x-1, y), (x+1, y), (x, y-1), (x, y+1)]:
            if 0 <= nx < w and 0 <= ny < h and result[ny, nx] == 0:
                if abs(int(gray[ny, nx]) - ref) <= tolerance:
                     result[ny, nx] = 255
                     queue.append((nx, ny))
    return result
# EDIT: seed is (x,y); tolerance is an intensity difference.
# save_image("grown.png", grow(g, (40, 50), 15))
save_image("adaptive.png", adaptive)


# %% Lab 05 | Watershed and clustering
def watershed_bright(image, distance_fraction=0.5):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    _, binary = cv.threshold(gray, 0, 255,
                             cv.THRESH_BINARY | cv.THRESH_OTSU)
    se = np.ones((3, 3), np.uint8)
    clean = cv.morphologyEx(binary, cv.MORPH_OPEN, se, iterations=2)
    if not clean.any() or clean.all():
        raise ValueError("Expected foreground and background")
    bg_area = cv.dilate(clean, se, iterations=3)
    distance = cv.distanceTransform(clean, cv.DIST_L2, 5)
    fg = np.uint8(distance > distance_fraction * distance.max()) * 255
    unknown = cv.subtract(bg_area, fg)
    _, markers = cv.connectedComponents(fg)
    markers += 1                              # background becomes 1
    markers[unknown > 0] = 0
    cv.watershed(image, markers)               # modifies int32 markers
    display = image.copy()
    display[markers == -1] = (0, 0, 255)
    return markers, display

def cluster_colors(image, k):
    data = np.float32(image.reshape(-1, 3))
    criteria = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER,
                50, 0.2)
    compactness, labels, centers = cv.kmeans(
        data, k, None, criteria, 5, cv.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    colors = u8(centers)[labels].reshape(image.shape)
    return labels.reshape(image.shape[:2]), colors

# Use THRESH_BINARY_INV for dark objects on bright background.
# Markers > 1: objects. Use K <= number of pixels for k-means.
# EDIT: use an image with bright objects and a dark background.
# markers, preview = watershed_bright(read_image("coins.jpg"), distance_fraction=.5)
# print("Object count:", np.count_nonzero(np.unique(markers) > 1))
# save_image("watershed.png", preview)
# labels, preview = cluster_colors(read_image("tray.jpg"), k=3)  # EDIT k.
# save_image("clusters.png", preview)


# %% Lab 06 | Haar wavelet, Hough lines and circles
# EDIT: point to the image for THIS question.
img = read_image("input.jpg")
g = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
h, w = g.shape

def haar2(gray):
    # One-level orthonormal Haar, replicate-pad odd dimensions.
    x = gray.astype(np.float32)
    x = np.pad(x, ((0, x.shape[0] % 2), (0, x.shape[1] % 2)),
               mode="edge")
    a, b = x[::2, ::2], x[::2, 1::2]
    c, d = x[1::2, ::2], x[1::2, 1::2]
    return ((a+b+c+d)/2, (a-b+c-d)/2, (a+b-c-d)/2, (a-b-c+d)/2)

def inverse_haar2(bands, original_shape):
    ll, dx, dy, dd = bands
    x = np.empty((ll.shape[0]*2, ll.shape[1]*2), np.float32)
    x[::2, ::2] = (ll+dx+dy+dd)/2
    x[::2, 1::2] = (ll-dx+dy-dd)/2
    x[1::2, ::2] = (ll+dx-dy-dd)/2
    x[1::2, 1::2] = (ll-dx-dy+dd)/2
    h, w = original_shape
    return x[:h, :w]

ll, dx, dy, dd = haar2(g)
approximation = u8(inverse_haar2((ll, dx*0, dy*0, dd*0), g.shape))
smooth = cv.GaussianBlur(g, (5, 5), 0)
edge = cv.Canny(smooth, 50, 150)
polar = cv.HoughLines(edge, 1, np.pi/180, 100)
lines = cv.HoughLinesP(edge, 1, np.pi/180, threshold=50,
                        minLineLength=40, maxLineGap=10)
line_view = img.copy()
if lines is not None:
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        cv.line(line_view, (x1, y1), (x2, y2), (0, 255, 0), 2)
circles = cv.HoughCircles(cv.medianBlur(g, 5), cv.HOUGH_GRADIENT,
                           dp=1.2, minDist=25, param1=100, param2=25,
                           minRadius=8, maxRadius=80)
circle_view = img.copy()
if circles is not None:
    for x, y, radius in np.rint(circles[0]).astype(int):
        cv.circle(circle_view, (x, y), radius, (0, 255, 0), 2)


# %% Lab 06 | SIFT, matching and RANSAC
def sift_align(gray_a, gray_b):
    sift = cv.SIFT_create()
    ka, da = sift.detectAndCompute(gray_a, None)
    kb, db = sift.detectAndCompute(gray_b, None)
    if da is None or db is None or len(db) < 2:
        raise ValueError("Too few descriptors")
    pairs = cv.BFMatcher(cv.NORM_L2).knnMatch(da, db, k=2)
    good = []
    for neighbors in pairs:
        if len(neighbors) == 2:
            best, second = neighbors
            if best.distance < 0.75 * second.distance:
                good.append(best)
    if len(good) < 4:
        raise ValueError("Need at least four good correspondences")
    src = np.float32([ka[m.queryIdx].pt for m in good])
    dst = np.float32([kb[m.trainIdx].pt for m in good])
    H, inliers = cv.findHomography(src, dst, cv.RANSAC, 4.0)
    if H is None or inliers is None:
        raise ValueError("Homography estimation failed")
    keep = inliers.ravel().tolist()
    matches = cv.drawMatches(gray_a, ka, gray_b, kb, good, None,
                             matchesMask=keep,
                             flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    hb, wb = gray_b.shape
    aligned = cv.warpPerspective(gray_a, H, (wb, hb))
    return H, aligned, matches, sum(keep)

orb = cv.ORB_create(nfeatures=1000)
binary_matcher = cv.BFMatcher(cv.NORM_HAMMING)

# SIFT descriptors: float, L2. Standard ORB descriptors: binary, Hamming.
# RANSAC's threshold above is in destination pixels.
# EDIT: reference should appear in the second image, ideally on a plane.
# ref = read_image("reference.jpg", gray=True)
# scene = read_image("scene.jpg", gray=True)
# H, aligned, matches, count = sift_align(ref, scene)
# save_image("sift_inliers.png", matches)


# %% Lab 07 | Checkerboard calibration and reprojection error
from pathlib import Path

def calibrate(paths, pattern, square_size):
    cols, rows = pattern                      # inner corners
    obj = np.zeros((rows*cols, 3), dtype=np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    obj *= square_size
    obj_points, img_points = [], []
    size = None
    criteria = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER,
                30, 0.001)
    for path in paths:
        gray = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(path)
        wh = gray.shape[::-1]
        if size is None:
            size = wh
        if wh != size:
            raise ValueError("Calibration images must share a size")
        ok, corners = cv.findChessboardCorners(gray, pattern)
        if ok:
            cv.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            obj_points.append(obj.copy())
            img_points.append(corners)
    if not obj_points:
        raise ValueError("No checkerboard detections")
    rms, K, dist, rvecs, tvecs = cv.calibrateCamera(
        obj_points, img_points, size, None, None)
    squared, total_points = 0.0, 0
    for world, observed, rvec, tvec in zip(
            obj_points, img_points, rvecs, tvecs):
        predicted, _ = cv.projectPoints(world, rvec, tvec, K, dist)
        squared += np.sum((predicted-observed)**2)
        total_points += len(world)
    return K, dist, rms, np.sqrt(squared/total_points)

# Set pattern and square size to your checkerboard before running.
# K, dist, rms, check = calibrate(Path("board").glob("*.jpg"), (9, 6), 1.0)
def undistort_image(image, K, dist):
    h, w = image.shape[:2]
    new_K, roi = cv.getOptimalNewCameraMatrix(K, dist, (w, h), 1)
    return cv.undistort(image, K, dist, None, new_K), roi

# ok, rvec, tvec = cv.solvePnP(object_points, image_points, K, dist)
# R, _ = cv.Rodrigues(rvec)


# %% Lab 07 | 3D projection and triangulation
def project_world(points_xyz, rvec, tvec, K, dist):
    world = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
    pixels, _ = cv.projectPoints(world, rvec, tvec, K, dist)
    return pixels.reshape(-1, 2)

def projection_matrix(K, rvec, tvec):
    rotation, _ = cv.Rodrigues(rvec)
    extrinsics = np.column_stack((rotation, np.asarray(tvec).reshape(3)))
    return K @ extrinsics

def triangulate_normalized(xy1, xy2, K1, d1, K2, d2, Rt1, Rt2):
    # Corresponding observed pixels, each with shape (N,2).
    # Rt1 and Rt2: world-to-camera matrices with shape (3,4).
    p1 = np.asarray(xy1, np.float64).reshape(-1, 1, 2)
    p2 = np.asarray(xy2, np.float64).reshape(-1, 1, 2)
    n1 = cv.undistortPoints(p1, K1, d1).reshape(-1, 2).T
    n2 = cv.undistortPoints(p2, K2, d2).reshape(-1, 2).T
    q = cv.triangulatePoints(Rt1, Rt2, n1, n2)
    valid = ~np.isclose(q[3], 0)
    xyz = (q[:3, valid] / q[3, valid]).T
    return xyz, valid

# Check positive depth in both cameras and low reprojection error.
# Use normalized points with [R|t], or undistorted pixels with K@[R|t].


# %% Lab 08 | Box coordinates, annotation conversion and NMS
import csv

def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0, min(ay2, by2) - max(ay1, by1))
    intersection = iw * ih
    union = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - intersection
    return intersection / union if union > 0 else 0.0

def draw_detection(image, box, caption):
    x1, y1, x2, y2 = map(int, box)
    cv.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv.putText(image, caption, (x1, max(15, y1-4)),
               cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

def nms_by_class(boxes, scores, classes, score_min=0.25, iou_max=0.45):
    # xyxy input; OpenCV NMSBoxes accepts x,y,width,height.
    keep = []
    for c in sorted(set(classes)):
        ids = [i for i, label in enumerate(classes) if label == c]
        rects = [[x1, y1, x2-x1, y2-y1]
                 for x1, y1, x2, y2 in (boxes[i] for i in ids)]
        idx = cv.dnn.NMSBoxes(rects, [float(scores[i]) for i in ids],
                              score_min, iou_max)
        keep.extend(ids[int(j)] for j in np.asarray(idx).reshape(-1))
    return sorted(keep, key=lambda i: scores[i], reverse=True)

def write_frcnn_annotations(source_csv, destination, image_root):
    # Adapt incoming keys to actual CSV header.
    with open(source_csv, newline="") as src, open(destination, "w") as dst:
        for row in csv.DictReader(src):
            path = Path(image_root) / row["filename"]
            x1, y1, x2, y2 = [int(row[k]) for k in
                              ("xmin", "ymin", "xmax", "ymax")]
            if not (0 <= x1 < x2 and 0 <= y1 < y2):
                raise ValueError(f"Invalid box for {path}")
            dst.write(f"{path},{x1},{y1},{x2},{y2},{row['class']}\n")
# Optional original R-CNN proposal stage. Requires opencv-contrib-python 4.12.
def region_proposals(image, limit=1000):
    search = cv.ximgproc.segmentation.createSelectiveSearchSegmentation()
    search.setBaseImage(image)
    search.switchToSelectiveSearchFast()
    return [(x, y, x+w, y+h) for x,y,w,h in search.process()[:limit]]

# EDIT: configure the label CSV and image root to match your files.
# write_frcnn_annotations("labels.csv", "keras_annotations.txt", "images")


# %% Lab 09 | Local Darknet YOLOv3 and webcam
# Also run Lab 08 box helpers first for nms_by_class and draw_detection.
def darknet_detections(net, image, score_min=0.25):
    # Classic OpenCV Darknet Region output: class scores in row[5:].
    # This uses direct resize, so normalized coordinates scale by w/h.
    h, w = image.shape[:2]
    blob = cv.dnn.blobFromImage(image, 1/255.0, (416, 416),
                                  swapRB=True, crop=False)
    net.setInput(blob)
    outputs = net.forward(net.getUnconnectedOutLayersNames())
    boxes, scores, classes = [], [], []
    for output in outputs:
        for row in output:
            cid = int(np.argmax(row[5:]))
            score = float(row[5+cid])
            if score < score_min:
                continue
            cx, cy, bw, bh = row[:4] * [w, h, w, h]
            x1 = max(0, int(cx-bw/2))
            y1 = max(0, int(cy-bh/2))
            x2 = min(w-1, int(cx+bw/2))
            y2 = min(h-1, int(cy+bh/2))
            if x2 > x1 and y2 > y1:
                boxes.append([x1, y1, x2, y2])
                scores.append(score)
                classes.append(cid)
    for i in nms_by_class(boxes, scores, classes, score_min):
        yield boxes[i], scores[i], classes[i]

def show_video(source, annotate):
    cap = cv.VideoCapture(source)               # 0 or local video path
    if not cap.isOpened():
         cap.release()
         raise OSError(f"Cannot open capture source {source}")
    try:
         while True:
             ok, frame = cap.read()
             if not ok:
                 break
             annotate(frame)
             cv.imshow("Detection", frame)
             if cv.waitKey(1) & 0xFF == ord("q"):
                 break
    finally:
         cap.release()
         cv.destroyAllWindows()

# net = cv.dnn.readNetFromDarknet("yolov3.cfg", "yolov3.weights")
# def annotate(frame):
#     for box, score, label in darknet_detections(net, frame):
#         draw_detection(frame, box, f"{label}: {score:.2f}")
# show_video(0, annotate)


# %% Lab 09 | SSD-style output and generic local DNN helpers
def ssd_caffe_detections(net, image, threshold=0.5):
    # Preprocessing for common Caffe MobileNet-SSD, check local model.
    h, w = image.shape[:2]
    blob = cv.dnn.blobFromImage(image, 1/127.5, (300, 300),
                                 (127.5, 127.5, 127.5),
                                 swapRB=False, crop=False)
    net.setInput(blob)
    detections = net.forward()
    # DetectionOutput format: [batch, class, score, x1, y1, x2, y2].
    for row in detections.reshape(-1, 7):
        _, label, score, *box = row
        if score < threshold:
            continue
        box = np.rint(np.asarray(box) * [w, h, w, h]).astype(int)
        box[::2] = np.clip(box[::2], 0, w-1)
        box[1::2] = np.clip(box[1::2], 0, h-1)
        if box[2] > box[0] and box[3] > box[1]:
            yield box, float(score), int(label)

# net = cv.dnn.readNetFromCaffe("deploy.prototxt", "model.caffemodel")
# Use this loader only for compatible local Caffe assets.

def inspect_onnx_outputs(model_path, blob):
    net = cv.dnn.readNetFromONNX(model_path)
    net.setInput(blob)
    names = net.getUnconnectedOutLayersNames()
    outputs = net.forward(names)
    return {name: output.shape for name, output in zip(names, outputs)}

def unletterbox(boxes, scale, pad_x, pad_y, width, height):
    xyxy = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    xyxy[:, ::2] = (xyxy[:, ::2] - pad_x) / scale
    xyxy[:, 1::2] = (xyxy[:, 1::2] - pad_y) / scale
    xyxy[:, ::2] = np.clip(xyxy[:, ::2], 0, width-1)
    xyxy[:, 1::2] = np.clip(xyxy[:, 1::2], 0, height-1)
    return xyxy

# Faster R-CNN, YOLO ONNX, RetinaNet and pose exports vary.
# Inspect names/shapes and use that model's preprocessing and decoder.
# For pose visualization, draw points and connect known skeleton pairs.
def draw_pose(image, points, links, cutoff=0.3):
    for x, y, score in points:
        if score >= cutoff:
            cv.circle(image, (int(x), int(y)), 3, (0, 255, 0), -1)
    for a, b in links:
        if min(points[a][2], points[b][2]) >= cutoff:
            p, q = (tuple(map(int, points[i][:2])) for i in (a, b))
            cv.line(image, p, q, (255, 0, 0), 2)


# %% Labs 01–02 | Two-image mask, heatmap fusion and video I/O
# Run setup first. EDIT the two paths. For fusion the inputs must already
# be registered and cover the same scene in the same coordinate system.
a = read_image("first.jpg")
b = read_image("second.jpg")
h, w = a.shape[:2]
b = cv.resize(b, (w,h))
mask = np.zeros((h,w), np.uint8)
cv.circle(mask, (w//2,h//2), min(h,w)//4, 255, -1)  # EDIT center/radius.
foreground = cv.bitwise_and(a,a,mask=mask)
background = cv.bitwise_and(b,b,mask=cv.bitwise_not(mask))
save_image("composite.png", cv.bitwise_or(foreground,background))

ea = cv.equalizeHist(cv.cvtColor(a,cv.COLOR_BGR2GRAY))
eb = cv.equalizeHist(cv.cvtColor(b,cv.COLOR_BGR2GRAY))
fused = cv.addWeighted(ea,.65,eb,.35,0)  # EDIT weights.
save_image("fused.png", cv.applyColorMap(fused,cv.COLORMAP_JET))


# %% Labs 02/09 | Read video and save raw + enhanced frames
source = "input.mp4"  # EDIT: local file or integer 0 for a webcam.
target = "comparison.mp4"  # EDIT: output path.
cap = cv.VideoCapture(source)
writer = None
try:
    if not cap.isOpened():
        raise OSError(f"Cannot open {source}")
    fps = cap.get(cv.CAP_PROP_FPS) or 25
    for frame_number in range(300):  # EDIT: max number of frames to process.
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
        enhanced = cv.applyColorMap(cv.equalizeHist(gray),cv.COLORMAP_JET)
        combined = np.hstack((frame,enhanced))
        if writer is None:
            h,w = combined.shape[:2]
            writer = cv.VideoWriter(target,cv.VideoWriter_fourcc(*"mp4v"),fps,(w,h))
            if not writer.isOpened():
                raise OSError(f"Cannot write {target}")
        writer.write(combined)
        # Desktop GUI option: cv.imshow("Comparison", combined)
        # if cv.waitKey(1) & 0xff == ord("q"):
        #     break
    if writer is None:
        raise ValueError("No frames decoded")
finally:
    cap.release()
    if writer is not None:
        writer.release()


# %% Lab 06 | Wavelet denoising and candidate anomalies
# Optional dependency: PyWavelets 1.8+. EDIT path to one numeric column.
def wavelet_residual(path, multiplier=3):
    import pywt
    signal = np.loadtxt(path, delimiter=",", ndmin=1)
    if signal.ndim != 1 or len(signal) < 8:
        raise ValueError("Use a one-column file with at least eight samples")
    coeffs = pywt.wavedec(signal,"db2")
    detail = coeffs[-1]
    noise = np.median(np.abs(detail-np.median(detail)))/.6745
    cutoff = noise*np.sqrt(2*np.log(len(signal)))
    details = [pywt.threshold(c,cutoff,"soft") if cutoff > 0 else c
               for c in coeffs[1:]]
    denoised = pywt.waverec([coeffs[0],*details],"db2")[:len(signal)]
    residual = signal-denoised
    center = np.median(residual)
    spread = 1.4826*np.median(np.abs(residual-center))
    anomalies = np.flatnonzero(np.abs(residual-center) > max(multiplier*spread,1e-9))
    return denoised,residual,anomalies

# denoised, residual, candidates = wavelet_residual("vibration.csv")


# %% Python | Loops, indexing and files
from pathlib import Path
import csv
from collections import Counter

# range(start, stop, step); stop is excluded.
for i in range(0, 10, 2):
    print(i)

def clip_point(x, y, width, height):
    return max(0, min(x, width-1)), max(0, min(y, height-1))

def files_in(folder):
    return sorted(p for p in Path(folder).glob("*")
                  if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

def read_rows(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))

def write_rows(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)

def group_annotations(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["filename"], []).append(row)
    return grouped

def counts_by_label(rows):
    return Counter(row["class"] for row in rows)

def ranked_detections(detections):
    # Each tuple stores (box, score, class_id).
    return sorted(detections, key=lambda entry: entry[1], reverse=True)

# enumerate gives (index, item). zip stops at shortest iterable.
# [:] copies a list shallowly. A = B aliases the same object.
# // is floor division. / gives a floating-point quotient.
# max(items, key=...) requires a nonempty iterable or default.
# f"{score:.2f}" formats to two decimal places.
# A mutable default list is shared across calls. Use None instead.


# %% Python | Image arrays used with OpenCV
import numpy as np
import cv2 as cv

def channel_summary(image):
    h, w = image.shape[:2]
    if image.ndim == 2:
        return h, w, float(image.mean())
    return h, w, image.mean(axis=(0, 1))

def crop(image, x1, y1, x2, y2):
    h, w = image.shape[:2]
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x1 >= x2 or y1 >= y2:
        raise ValueError("Empty crop")
    return image[y1:y2, x1:x2].copy()

def color_columns(image):
    b, g, r = cv.split(image)
    return np.column_stack((b.ravel(), g.ravel(), r.ravel()))

def masked_mean(gray, mask):
    selected = gray[mask != 0]
    return float(selected.mean()) if selected.size else None

def threshold_array(gray, cutoff):
    selected = gray > cutoff                 # bool array
    return selected.astype(np.uint8) * 255   # uint8 mask

def replace_pixels(image, mask, bgr):
    result = image.copy()
    result[mask != 0] = bgr                  # broadcasts 3 channels
    return result

def safe_difference(a, b):
    return a.astype(np.float32) - b.astype(np.float32)

def to_image(data):
    return np.clip(np.rint(data), 0, 255).astype(np.uint8)

# NumPy arrays use & and | for elementwise logic. Parenthesize tests.
# mask = (gray >= lo) & (gray <= hi)
# reshape(-1, 3) preserves total elements and infers the first dimension.
# ravel() returns a view if possible; flatten() makes a copy.
# arr.min(axis=0) removes the first axis; use keepdims=True to preserve it.
# Use @ for matrix multiplication and * for elementwise multiplication.


# %% Python | Manual image algorithms with Python arrays
import numpy as np

def counts_loop(gray):
    counts = [0] * 256
    for row in gray:
        for value in row:
            counts[int(value)] += 1
    return counts

def prefix_sum(counts):
    total = 0
    out = []
    for count in counts:
        total += count
        out.append(total)
    return out

def apply_lut_loop(gray, lut):
    h, w = gray.shape
    dst = np.empty_like(gray)
    for y in range(h):
        for x in range(w):
            dst[y, x] = lut[int(gray[y, x])]
    return dst

def apply_lut_array(gray, lut):
    return np.asarray(lut, dtype=np.uint8)[gray]

def affine_points(points, M):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    p = np.column_stack((points, np.ones(len(points))))
    return p @ np.asarray(M).T               # rows hold points

def projective_points(points, H):
    q = affine_points(points, H)             # H is 3x3 here
    if np.any(np.isclose(q[:, 2], 0)):
        raise ValueError("A point maps to infinity")
    return q[:, :2] / q[:, 2:3]

# .shape, .dtype and .size are attributes, so omit parentheses.
# int(x) truncates toward zero. np.rint(x) rounds to nearest integer.
# For 8-bit image arithmetic, cast first and clip before casting back.
# np.flatnonzero(mask) returns flattened indices of truthy elements.
# y, x = np.nonzero(mask) returns indices by array axis.


# %% Lab 06 | Panorama from a fitted homography
# Run the SIFT matching cell first. H must map the left image to the right.
def stitch_pair(left, right, H):
    lh, lw = left.shape[:2]
    rh, rw = right.shape[:2]
    left_corners = np.float32([[[0,0],[lw-1,0],[lw-1,lh-1],[0,lh-1]]])
    projected = cv.perspectiveTransform(left_corners, H)[0]
    right_corners = np.float32([[0,0],[rw-1,0],[rw-1,rh-1],[0,rh-1]])
    all_corners = np.vstack((projected,right_corners))
    if not np.isfinite(all_corners).all() or np.abs(all_corners).max() > 30000:
        raise ValueError("Check your homography: projected corners are invalid")
    x0,y0 = np.floor(all_corners.min(axis=0)).astype(int)
    x1,y1 = np.ceil(all_corners.max(axis=0)).astype(int)
    size = (x1-x0+1,y1-y0+1)
    if size[0]*size[1] > 30_000_000:
        raise ValueError("Panorama canvas is too large; check your matches")
    T = np.float64([[1,0,-x0],[0,1,-y0],[0,0,1]])
    canvas = cv.warpPerspective(left,T@H,size)
    canvas[-y0:-y0+rh,-x0:-x0+rw] = right  # Right image owns the overlap.
    return canvas

# EDIT image paths. Fit H on gray; apply it to the same images in color.
# left, right = read_image("left.jpg"), read_image("right.jpg")
# H, _, _, _ = sift_align(cv.cvtColor(left,cv.COLOR_BGR2GRAY),
#                          cv.cvtColor(right,cv.COLOR_BGR2GRAY))
# save_image("panorama.png",stitch_pair(left,right,H))


# %% Labs 08–09 | Local Torchvision detectors and pose checkpoints
# Optional. PyTorch 2.7 / Torchvision 0.22, compatible local state dict.
# Run Lab 08 box helpers and Lab 09 draw_pose if using the examples.
def load_local_torchvision(kind, checkpoint):
    import torch
    from torchvision.models import detection

    constructors = {
        "faster_rcnn": detection.fasterrcnn_resnet50_fpn,
        "ssd": detection.ssd300_vgg16,
        "retinanet": detection.retinanet_resnet50_fpn,
        "pose": detection.keypointrcnn_resnet50_fpn,
    }
    # EDIT num_classes here if loading a custom non-COCO state dict.
    model = constructors[kind](weights=None, weights_backbone=None)
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
    return model.eval()


def torchvision_predict(model, bgr):
    import torch

    rgb = cv.cvtColor(bgr,cv.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2,0,1).float()/255
    with torch.inference_mode():
        return model([tensor])[0]  # Coordinates already map to the original image.


# EDIT kind, image path, weights and cutoff. Labels below are model IDs.
# model = load_local_torchvision("retinanet", "retinanet_resnet50_fpn.pth")
# image = read_image("input.jpg")
# prediction = torchvision_predict(model,image)
# for box, score, label in zip(prediction["boxes"].tolist(),
#                               prediction["scores"].tolist(),
#                               prediction["labels"].tolist()):
#     if score >= .5:
#         draw_detection(image,box,f"{label}: {score:.2f}")
# save_image("detections.png",image)

# EDIT pose checkpoint. Example assumes the COCO 17-keypoint ordering.
# model = load_local_torchvision("pose", "keypointrcnn_resnet50_fpn.pth")
# image = read_image("person.jpg")
# prediction = torchvision_predict(model,image)
# links = [(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),
#          (11,12),(11,13),(13,15),(12,14),(14,16)]
# for points, scores, person_score in zip(prediction["keypoints"].numpy(),
#         prediction["keypoints_scores"].numpy(), prediction["scores"].tolist()):
#     if person_score >= .7:
#         # EDIT cutoff 2.0; raw keypoint score, not a probability.
#         draw_pose(image,np.column_stack([points[:,:2],scores]),links,cutoff=2.0)
# save_image("pose.png",image)
