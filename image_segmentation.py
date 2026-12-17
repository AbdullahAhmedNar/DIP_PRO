"""
image_segmentation.py
=====================
The last option of the project: "Separate objects (segmentation)".

Two algorithms are implemented from scratch (only NumPy, no ready-made
cv2.Sobel / cv2.medianBlur / scipy.ndimage functions):

  1. edge_based_segmentation(img)
        grayscale -> Gaussian smoothing -> Sobel gradients
        -> non-maximum suppression -> hysteresis threshold
        -> morphological closing (dilate) to connect broken contours
        -> hole filling (flood fill the background from the border)
        -> connected-component labeling  => one label per object

  2. knn_color_segmentation(img)
        K-Nearest-Neighbours classification of every pixel in RGB space.
        The training colours (and their labels) are produced automatically
        with a small k-means++ pass, unless the caller supplies seed colours.

Every function takes an image as a NumPy array, either
    (H, W)      grayscale   or
    (H, W, 3)   RGB,
and returns ``(labels, result_rgb)`` where ``labels`` is an int label map
(0 = background) and ``result_rgb`` is a uint8 RGB image ready to display
or download.
"""

from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------- #
#  Basic helpers
# --------------------------------------------------------------------------- #

def to_gray(img: np.ndarray) -> np.ndarray:
    """RGB -> gray with the formula used in the course: 0.299R + 0.587G + 0.114B."""
    img = np.asarray(img, dtype=np.float64)
    if img.ndim == 2:
        return img.copy()
    if img.ndim == 3 and img.shape[2] >= 3:
        return (0.299 * img[..., 0] + 0.587 * img[..., 1]
                + 0.114 * img[..., 2])
    raise ValueError("expected a (H,W) or (H,W,3) image")


def to_rgb(img: np.ndarray) -> np.ndarray:
    """Return the image as a float RGB array (grayscale is replicated 3x)."""
    img = np.asarray(img, dtype=np.float64)
    if img.ndim == 2:
        return np.stack([img, img, img], axis=-1)
    if img.ndim == 3 and img.shape[2] == 3:
        return img.copy()
    if img.ndim == 3 and img.shape[2] == 4:      # RGBA -> RGB
        return img[..., :3].copy()
    raise ValueError("expected a (H,W) or (H,W,3) image")


def gaussian_kernel(size: int = 5, sigma: float | None = None) -> np.ndarray:
    """Normalised 2-D Gaussian kernel (written by hand)."""
    if size % 2 == 0:
        size += 1
    if sigma is None:
        sigma = 0.3 * ((size - 1) * 0.5 - 1) + 0.8
    ax = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    k = np.exp(-(ax[:, None] ** 2 + ax[None, :] ** 2) / (2.0 * sigma * sigma))
    return k / k.sum()


def convolve2d(img: np.ndarray, kernel: np.ndarray,
               padding: str = "edge") -> np.ndarray:
    """Direct 2-D convolution (kernel is flipped), written with NumPy loops.

    ``padding='edge'`` replicates the border pixels so the output keeps the
    same size as the input and the borders are not darkened.
    """
    img = np.asarray(img, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)[::-1, ::-1]
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(img, ((ph, ph), (pw, pw)), mode=padding)
    out = np.zeros_like(img)
    for i in range(kh):
        for j in range(kw):
            out += kernel[i, j] * padded[i:i + img.shape[0],
                                         j:j + img.shape[1]]
    return out


# --------------------------------------------------------------------------- #
#  Edges  (Sobel)
# --------------------------------------------------------------------------- #

SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float64)

SOBEL_Y = np.array([[-1, -2, -1],
                    [0, 0, 0],
                    [1, 2, 1]], dtype=np.float64)


def sobel_gradients(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the Sobel gradients (gx, gy)."""
    return convolve2d(gray, SOBEL_X), convolve2d(gray, SOBEL_Y)


def sobel_magnitude(gray: np.ndarray) -> np.ndarray:
    """Sobel gradient magnitude, scaled to [0, 1] using the 99.5th percentile."""
    gx, gy = sobel_gradients(gray)
    mag = np.hypot(gx, gy)
    ref = np.percentile(mag, 99.5) if mag.size else 0.0
    if ref <= 0:
        return np.zeros_like(mag)
    return np.clip(mag / ref, 0.0, 1.0)


def non_max_suppression(mag: np.ndarray, gx: np.ndarray,
                        gy: np.ndarray) -> np.ndarray:
    """Thin the edges: keep a pixel only if it is the local maximum in the
    direction of the gradient.  Reduces the thick bands produced by Sobel
    to one-pixel edges, which close much better before hole filling."""
    angle = (np.rad2deg(np.arctan2(gy, gx)) + 180.0) % 180.0

    p = np.pad(mag, 1, mode="edge")
    north, south = p[:-2, 1:-1], p[2:, 1:-1]
    west, east = p[1:-1, :-2], p[1:-1, 2:]
    nw, ne = p[:-2, :-2], p[:-2, 2:]
    sw, se = p[2:, :-2], p[2:, 2:]

    bins = [angle < 22.5, angle < 67.5, angle < 112.5, angle < 157.5]
    first = np.select(bins, [east, ne, north, nw], default=east)
    second = np.select(bins, [west, sw, south, se], default=west)

    return np.where((mag >= first) & (mag >= second), mag, 0.0)


def hysteresis_threshold(mag: np.ndarray, low: float,
                         high: float) -> np.ndarray:
    """Double-threshold edge linking (as in Canny).

    Pixels above ``high`` are certainly edges; pixels between ``low`` and
    ``high`` are kept only if they are connected to a certain edge.  This
    turns broken edge fragments into long continuous contours.
    """
    weak = mag > low
    out = mag > high
    while True:
        grown = out.copy()
        grown[1:, :] |= out[:-1, :]
        grown[:-1, :] |= out[1:, :]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        grown &= weak
        if np.array_equal(grown, out):
            break
        out = grown
    return out


# --------------------------------------------------------------------------- #
#  Binary morphology (dilate / erode)
# --------------------------------------------------------------------------- #

def dilate(binary: np.ndarray, iterations: int = 1,
           structure: np.ndarray | None = None) -> np.ndarray:
    """Binary dilation: a pixel becomes 1 if any neighbour in the structuring
    element is 1.  Used here to connect small gaps in the edge contours."""
    out = np.asarray(binary, dtype=bool)
    if structure is None:
        structure = np.ones((3, 3), dtype=bool)
    sh, sw = structure.shape
    ph, pw = sh // 2, sw // 2
    for _ in range(iterations):
        padded = np.pad(out, ((ph, ph), (pw, pw)),
                        mode="constant", constant_values=False)
        acc = np.zeros_like(out)
        for i in range(sh):
            for j in range(sw):
                if structure[i, j]:
                    acc |= padded[i:i + out.shape[0], j:j + out.shape[1]]
        out = acc
    return out


def erode(binary: np.ndarray, iterations: int = 1,
          structure: np.ndarray | None = None) -> np.ndarray:
    """Binary erosion, implemented as dilation of the complement."""
    return ~dilate(~np.asarray(binary, dtype=bool), iterations, structure)


# --------------------------------------------------------------------------- #
#  Hole filling
# --------------------------------------------------------------------------- #

def hole_filling(binary: np.ndarray) -> np.ndarray:
    """Fill the "holes" of a binary image.

    Idea: the background is everything that can be reached from the image
    border by moving through background pixels.  Background pixels that
    *cannot* be reached are holes enclosed by the object, so they are set
    to foreground.  The flood fill is done with vectorised NumPy updates
    instead of a Python queue, which keeps it fast.
    """
    obj = np.asarray(binary, dtype=bool)
    bg = ~obj
    reached = np.zeros_like(bg)
    reached[0, :] = bg[0, :]
    reached[-1, :] = bg[-1, :]
    reached[:, 0] = bg[:, 0]
    reached[:, -1] = bg[:, -1]

    while True:
        new = reached.copy()
        new[1:, :] |= reached[:-1, :]
        new[:-1, :] |= reached[1:, :]
        new[:, 1:] |= reached[:, :-1]
        new[:, :-1] |= reached[:, 1:]
        new &= bg
        if np.array_equal(new, reached):
            break
        reached = new

    holes = bg & ~reached
    return obj | holes


# --------------------------------------------------------------------------- #
#  Connected components (two-pass, union-find)
# --------------------------------------------------------------------------- #

def connected_components(binary: np.ndarray,
                         connectivity: int = 8) -> tuple[np.ndarray, int]:
    """Label every connected foreground region with a unique integer.

    Classic two-pass algorithm:
      pass 1 - assign provisional labels and merge equal neighbours in a
               union-find structure,
      pass 2 - replace every provisional label by its set root and compact
               the labels to 1..N.  0 is background.
    """
    fg = np.asarray(binary, dtype=bool)
    h, w = fg.shape
    labels = np.zeros((h, w), dtype=np.int32)
    parent = [0]

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    if connectivity == 4:
        offsets = ((-1, 0), (0, -1))
    else:
        offsets = ((-1, -1), (-1, 0), (-1, 1), (0, -1))

    nxt = 0
    for i in range(h):
        for j in range(w):
            if not fg[i, j]:
                continue
            neighbours = []
            for di, dj in offsets:
                ni, nj = i + di, j + dj
                if 0 <= ni < h and 0 <= nj < w and labels[ni, nj]:
                    neighbours.append(int(labels[ni, nj]))
            if not neighbours:
                nxt += 1
                labels[i, j] = nxt
                parent.append(nxt)
            else:
                labels[i, j] = neighbours[0]
                for n in neighbours[1:]:
                    union(neighbours[0], n)

    # second pass: point every pixel to the root of its set
    for i in range(h):
        row = labels[i]
        for j in range(w):
            if row[j]:
                row[j] = find(row[j])

    # compact 1..N (np.unique is sorted, so searchsorted gives the new ids)
    uniq = np.unique(labels)
    uniq = uniq[uniq != 0]
    out = np.zeros_like(labels)
    mask = labels != 0
    if uniq.size:
        out[mask] = np.searchsorted(uniq, labels[mask]) + 1
    return out, int(uniq.size)


def filter_components(labels: np.ndarray,
                      min_area: int = 1) -> tuple[np.ndarray, int]:
    """Remove regions smaller than ``min_area`` pixels and relabel 1..N."""
    labels = np.asarray(labels, dtype=np.int32)
    if min_area <= 1 or labels.size == 0:
        return labels, int(labels.max())
    counts = np.bincount(labels.ravel())
    keep = counts >= min_area
    keep[0] = False
    out = np.where(keep[labels], labels, 0)

    uniq = np.unique(out)
    uniq = uniq[uniq != 0]
    remap = np.zeros(counts.shape, dtype=np.int32)
    remap[uniq] = np.arange(1, uniq.size + 1)
    return remap[out], int(uniq.size)


def remove_border_regions(labels: np.ndarray) -> np.ndarray:
    """Drop regions that touch the image border.

    In a normal photo the background always runs to the border, while the
    object we want to separate is inside the frame.  If *every* region
    touches the border, the largest one is kept instead so the function
    never returns an empty result.
    """
    labels = np.asarray(labels, dtype=np.int32)
    border = np.concatenate([labels[0, :], labels[-1, :],
                             labels[:, 0], labels[:, -1]])
    touching = set(int(v) for v in np.unique(border) if v)

    out = labels.copy()
    for value in touching:
        out[labels == value] = 0

    if out.max() == 0 and labels.max() > 0:
        counts = np.bincount(labels.ravel())
        counts[0] = 0
        largest = int(counts.argmax())
        out = np.where(labels == largest, labels, 0)

    # keep the labels compact (1..N) after removing regions
    uniq = np.unique(out)
    uniq = uniq[uniq != 0]
    remap = np.zeros(int(out.max()) + 1, dtype=np.int32)
    if uniq.size:
        remap[uniq] = np.arange(1, uniq.size + 1)
    return remap[out]


def mode_filter(labels: np.ndarray, size: int = 3,
                rounds: int = 1) -> np.ndarray:
    """Majority (mode) filter on a label map - removes speckle noise.

    For every pixel the most frequent label in its ``size x size``
    neighbourhood wins.  Implemented with one box sum per label value.
    """
    labels = np.asarray(labels, dtype=np.int32)
    if size < 3:
        return labels
    kernel = np.ones((size, size), dtype=np.float64)
    for _ in range(max(1, rounds)):
        best = np.full(labels.shape, -1, dtype=np.int32)
        best_count = np.zeros(labels.shape, dtype=np.int32)
        for value in np.unique(labels):
            counts = np.rint(
                convolve2d((labels == value).astype(np.float64),
                           kernel, padding="edge")
            ).astype(np.int32)
            better = counts > best_count
            best[better] = value
            best_count[better] = counts[better]
        labels = best
    return labels


# --------------------------------------------------------------------------- #
#  Colouring of the label map
# --------------------------------------------------------------------------- #

PALETTE = np.array([
    [230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200],
    [245, 130, 48], [145, 30, 180], [70, 240, 240], [240, 50, 230],
    [210, 245, 60], [0, 0, 128], [170, 110, 40], [128, 0, 0],
    [128, 128, 0], [0, 128, 128], [128, 0, 128], [255, 255, 255],
], dtype=np.uint8)


def colorize_labels(labels: np.ndarray,
                    background: tuple[int, int, int] = (15, 15, 15)) -> np.ndarray:
    """Convert a label map into an RGB image, one colour per region."""
    labels = np.asarray(labels)
    out = np.empty(labels.shape + (3,), dtype=np.uint8)
    out[:] = background
    for value in np.unique(labels):
        if value == 0:
            continue
        out[labels == value] = PALETTE[(int(value) - 1) % len(PALETTE)]
    return out


# --------------------------------------------------------------------------- #
#  Algorithm 1: edge-based segmentation + hole filling
# --------------------------------------------------------------------------- #

def edge_based_segmentation(
    img: np.ndarray,
    threshold: float = 0.12,
    low_ratio: float = 0.35,
    smooth_sigma: float = 1.2,
    close_iterations: int = 2,
    min_area: int = 300,
    noise_area_ratio: float = 0.002,
    discard_border: bool = True,
    connectivity: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Separate objects using their edges.

    Steps
    -----
    1. convert to gray and smooth with a Gaussian kernel (removes noise so
       the edges are cleaner),
    2. compute the Sobel gradients; thin the edges with non-maximum
       suppression (one-pixel edges),
    3. keep strong edges and the weak edges connected to them (hysteresis),
       so broken contours become continuous,
    4. dilate the edge map a few times to close the remaining gaps,
    5. fill the holes of the edge map: every region completely surrounded
       by edges becomes foreground,
    6. keep only the filled interiors (remove the edge lines themselves),
       then grow the regions back to recover the border pixels,
    7. label the connected regions, discard regions smaller than
       ``min_area`` and (optionally) regions touching the image border.

    Parameters
    ----------
    threshold : float
        Strong-edge threshold as a fraction (0..1) of the normalised Sobel
        magnitude.  Lower -> more edges (more objects, more noise).
    low_ratio : float
        Weak threshold = ``threshold * low_ratio`` (hysteresis link level).
    smooth_sigma : float
        Standard deviation of the Gaussian smoothing before Sobel.
    close_iterations : int
        Number of dilations used to connect broken contours.
    min_area : int
        Regions with fewer pixels than this are discarded as noise.
    noise_area_ratio : float
        Extra noise guard: regions smaller than ``ratio * image_area`` are
        also discarded.  Small loops created by sensor noise grow with the
        image resolution, so a fixed pixel limit is not enough on large
        images.  Set to 0 to disable.
    discard_border : bool
        Remove regions that touch the image border (usually the background).

    Returns
    -------
    labels : ndarray (H, W) int
        Object label of each pixel (0 = background).
    result : ndarray (H, W, 3) uint8
        Coloured segmentation ready to display / download.
    """
    gray = to_gray(img)
    smooth = convolve2d(gray, gaussian_kernel(5, smooth_sigma))

    gx, gy = sobel_gradients(smooth)
    mag = np.hypot(gx, gy)
    ref = np.percentile(mag, 99.5) if mag.size else 0.0
    mag = np.zeros_like(mag) if ref <= 0 else np.clip(mag / ref, 0.0, 1.0)
    mag = non_max_suppression(mag, gx, gy)

    edges = hysteresis_threshold(mag, threshold * low_ratio, threshold)
    if close_iterations > 0:
        edges = dilate(edges, iterations=close_iterations)

    filled = hole_filling(edges)          # edge map with all enclosed holes filled
    mask = filled & ~edges                # the enclosed interiors only
    mask = hole_filling(mask)             # fill small noise holes inside objects
    if close_iterations > 0:
        mask = dilate(mask, iterations=close_iterations)

    labels, _ = connected_components(mask, connectivity=connectivity)
    height, width = gray.shape
    area_floor = int(max(0.0, noise_area_ratio) * height * width)
    labels, _ = filter_components(labels, min_area=max(min_area, area_floor))
    if discard_border:
        labels = remove_border_regions(labels)
    return labels, colorize_labels(labels)


# --------------------------------------------------------------------------- #
#  Algorithm 2: KNN colour segmentation
# --------------------------------------------------------------------------- #

def _sq_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared Euclidean distance between every row of a and every row of b."""
    return ((a * a).sum(axis=1)[:, None]
            + (b * b).sum(axis=1)[None, :]
            - 2.0 * a @ b.T)


def kmeans_colors(pixels: np.ndarray, k: int, iterations: int = 20,
                  seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Very small k-means used only to give the KNN training pixels labels.

    The initial centres are chosen with k-means++ (the next centre is more
    likely to be a colour far away from the centres already chosen), which
    avoids merging two clearly different colours into one class.
    Returns ``(labels, centers)`` where labels[i] is the cluster of pixels[i].
    """
    pixels = np.asarray(pixels, dtype=np.float64)
    n = len(pixels)
    k = max(1, min(k, n))
    rng = np.random.default_rng(seed)

    # --- k-means++ initialisation ---------------------------------------- #
    centers = [pixels[rng.integers(n)]]
    for _ in range(1, k):
        d2 = np.min(_sq_distances(pixels, np.array(centers)), axis=1)
        d2 = np.maximum(d2, 0.0)          # squash tiny negative rounding errors
        total = d2.sum()
        if total <= 0:
            centers.append(pixels[rng.integers(n)])
        else:
            index = rng.choice(n, p=d2 / total)
            centers.append(pixels[index])
    centers = np.array(centers)

    labels = np.full(n, -1, dtype=np.int32)
    for _ in range(iterations):
        new_labels = _sq_distances(pixels, centers).argmin(axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            members = labels == c
            if members.any():
                centers[c] = pixels[members].mean(axis=0)
            else:                       # empty cluster: re-seed it
                centers[c] = pixels[rng.integers(n)]

    return labels, centers


def merge_close_centers(labels: np.ndarray, centers: np.ndarray,
                        threshold: float) -> tuple[np.ndarray, int]:
    """Merge k-means classes whose centres are closer than ``threshold``.

    Without this, k-means can split one uniform colour (e.g. the sky) into
    two nearly identical classes, which shows up as speckle noise.
    Returns the relabelled array (0..C-1) and the new number of classes.
    """
    n = len(centers)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if np.linalg.norm(centers[i] - centers[j]) < threshold:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)

    roots = np.array([find(i) for i in range(n)])
    uniq = np.unique(roots)
    remap = {int(old): new for new, old in enumerate(uniq)}
    new_labels = np.array([remap[int(roots[v])] for v in labels],
                          dtype=np.int32)
    return new_labels, len(uniq)


def knn_classify(points: np.ndarray, train_x: np.ndarray,
                 train_y: np.ndarray, k: int = 5,
                 n_classes: int | None = None,
                 chunk_size: int = 8192) -> np.ndarray:
    """Classify every row of ``points`` with a K-nearest-neighbours vote.

    The vote is distance-weighted (closer neighbours count more), which
    also resolves ties when very few training points are given.
    Distances are computed in chunks so that even large images do not need
    a huge (pixels x training pixels) matrix in memory at once.
    """
    points = np.asarray(points, dtype=np.float32)
    train_x = np.asarray(train_x, dtype=np.float32)
    train_y = np.asarray(train_y, dtype=np.int32)
    if n_classes is None:
        n_classes = int(train_y.max()) + 1
    k = max(1, min(k, len(train_y)))

    train_sq = (train_x * train_x).sum(axis=1)
    classes = np.arange(n_classes, dtype=np.int32)
    out = np.empty(len(points), dtype=np.int32)

    for start in range(0, len(points), chunk_size):
        chunk = points[start:start + chunk_size]
        d = ((chunk * chunk).sum(axis=1)[:, None]
             + train_sq[None, :]
             - 2.0 * chunk @ train_x.T)
        nearest = np.argpartition(d, k - 1, axis=1)[:, :k]

        nearest_dist = np.take_along_axis(d, nearest, axis=1)
        weights = 1.0 / (np.maximum(nearest_dist, 0.0) + 1e-3)
        votes = train_y[nearest]                     # (chunk, k)

        # weighted vote, vectorised: one mask per class
        score = ((votes[:, None, :] == classes[None, :, None])
                 * weights[:, None, :]).sum(axis=2)
        out[start:start + len(chunk)] = score.argmax(axis=1)

    return out


def knn_color_segmentation(
    img: np.ndarray,
    k: int = 7,
    n_colors: int = 5,
    sample_step: int = 5,
    max_train: int = 500,
    smooth_sigma: float = 1.2,
    merge_threshold: float = 25.0,
    mode_size: int = 3,
    mode_rounds: int = 2,
    seeds: np.ndarray | None = None,
    seed: int = 0,
    min_area: int = 400,
) -> tuple[np.ndarray, np.ndarray]:
    """Segment the image by colour with a KNN classifier in RGB space.

    Without ``seeds`` the training set is built automatically:

    1. lightly smooth the image so single-pixel noise does not vote,
    2. take every ``sample_step``-th pixel as a small sample of the image,
    3. group those colours with k-means++ into ``n_colors`` pseudo-classes,
       then merge classes whose centres are almost identical,
    4. keep at most ``max_train`` of them as the KNN training set,
    5. classify *every* pixel by a majority vote of its ``k`` nearest
       training colours,
    6. clean the result with a majority filter and drop tiny regions.

    Parameters
    ----------
    k : int
        Number of neighbours used for the vote.
    n_colors : int
        Number of colour classes produced by k-means (2-6 is usually good).
    sample_step : int
        Sampling step for the training pixels (bigger = faster, less accurate).
    max_train : int
        Upper bound on the number of training pixels.
    smooth_sigma : float
        Gaussian smoothing applied to the image before classification
        (0 disables it).
    merge_threshold : float
        K-means classes closer than this RGB distance are merged.
    mode_size, mode_rounds : int
        Majority-filter size and number of passes used to remove speckles.
    seeds : ndarray, optional
        Manual training data with shape (m, 4): ``[R, G, B, class]``.
        When given, k-means is skipped and these colours are used directly.
    min_area : int
        If > 1, colour regions smaller than this many pixels are removed.

    Returns
    -------
    labels : ndarray (H, W) int32
        1-based colour-region labels (0 = removed/background).
    result : ndarray (H, W, 3) uint8
        Coloured segmentation ready to display / download.
    """
    rgb = np.clip(to_rgb(img), 0.0, 255.0)
    if smooth_sigma > 0:
        kernel = gaussian_kernel(5, smooth_sigma)
        rgb = np.stack([convolve2d(rgb[..., c], kernel) for c in range(3)],
                       axis=-1)

    h, w = rgb.shape[:2]
    flat = rgb.reshape(-1, 3)
    rng = np.random.default_rng(seed)

    if seeds is not None:
        seeds = np.asarray(seeds, dtype=np.float64)
        if seeds.ndim != 2 or seeds.shape[1] != 4:
            raise ValueError("seeds must have shape (m, 4): R, G, B, class")
        train_x = seeds[:, :3]
        train_y = seeds[:, 3].astype(np.int32)
        n_classes = int(train_y.max()) + 1
    else:
        # 1) small sample of the image colours
        sample = flat[::max(1, sample_step)]
        if len(sample) > 2000:
            sample = sample[rng.choice(len(sample), 2000, replace=False)]

        # 2) automatic pseudo-labels (k-means++)
        sample_labels, centers = kmeans_colors(sample, n_colors, seed=seed)

        # 3) merge almost identical colours
        if merge_threshold > 0:
            sample_labels, n_classes = merge_close_centers(
                sample_labels, centers, merge_threshold)
        else:
            n_classes = n_colors

        # 4) cap the training set size
        if len(sample) > max_train:
            idx = rng.choice(len(sample), max_train, replace=False)
            train_x, train_y = sample[idx], sample_labels[idx]
        else:
            train_x, train_y = sample, sample_labels

    # 5) KNN vote for every pixel
    predicted = knn_classify(flat, train_x, train_y, k=k,
                             n_classes=n_classes)
    labels = (predicted + 1).reshape(h, w).astype(np.int32)

    # 6) majority filter + small-region removal
    if mode_size >= 3:
        labels = mode_filter(labels, size=mode_size, rounds=mode_rounds)
    if min_area > 1:
        labels, _ = filter_components(labels, min_area=min_area)
    return labels, colorize_labels(labels)


# --------------------------------------------------------------------------- #
#  Single entry point used by the web application
# --------------------------------------------------------------------------- #

def segment_objects(img: np.ndarray, method: str = "edges",
                    **params) -> tuple[np.ndarray, np.ndarray]:
    """Dispatch the user's choice to the right segmentation algorithm.

    ``method="edges"``     -> :func:`edge_based_segmentation`
    ``method="knn_color"`` -> :func:`knn_color_segmentation`

    Extra keyword arguments are passed to the chosen function.
    """
    if method in ("edges", "edge", "edges+fill"):
        return edge_based_segmentation(img, **params)
    if method in ("knn_color", "knn", "color"):
        return knn_color_segmentation(img, **params)
    raise ValueError(f"unknown segmentation method: {method!r}")


if __name__ == "__main__":              # tiny smoke test
    rng = np.random.default_rng(0)
    test = np.full((120, 160, 3), 110, dtype=np.uint8)
    test[25:80, 20:70] = (200, 40, 40)
    test[40:100, 95:145] = (40, 60, 210)
    test = np.clip(test + rng.normal(0, 4, test.shape), 0, 255).astype(np.uint8)

    lab_e, res_e = segment_objects(test, "edges")
    lab_k, res_k = segment_objects(test, "knn_color", n_colors=3)
    print("edge-based regions :", int(lab_e.max()))
    print("knn colour regions :", int(lab_k.max()))
