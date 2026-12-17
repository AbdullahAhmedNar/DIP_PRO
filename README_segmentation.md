# Segmentation (last option of the project)

Implementation of the **"Separate objects (segmentation)"** option from
`DIP_Project_Requirements.pdf`, written from scratch with NumPy only
(**no** `cv2.Sobel`, `cv2.medianBlur`, `scipy.ndimage`, ...).

Files:

| File | Purpose |
|---|---|
| `image_segmentation.py` | the two segmentation algorithms + helpers |
| `segmentation_demo.py` | runs both algorithms on an image and saves the results |

Install:

```bash
pip install numpy pillow
```

Run the demo:

```bash
python segmentation_demo.py path/to/image.jpg
# optional tuning
python segmentation_demo.py photo.png -o results --threshold 0.12 --min-area 300 --n-colors 5 --k 7
```

Outputs (`segmentation_results/` by default):

* `edge_based.png` – objects found with the edge algorithm
* `knn_color.png` – colour regions found with KNN
* `comparison.png` – original + the two results side by side

## 1. Edge-based segmentation + hole filling

`edge_based_segmentation(img)` pipeline:

1. RGB → gray (`0.299R + 0.587G + 0.114B`) and Gaussian smoothing.
2. Sobel gradients `gx`, `gy` → magnitude.
3. **Non-maximum suppression** thins the edges to one pixel.
4. **Hysteresis thresholding** keeps strong edges and weak edges connected
   to them, so broken contours become continuous.
5. Dilation closes the remaining small gaps.
6. **Hole filling**: flood-fill the background from the image border; every
   background region that cannot be reached is a hole inside an object and
   is filled. A second filling pass removes noise specks inside objects.
7. Connected-component labeling (two-pass union-find) gives one label per
   object; tiny regions and (by default) regions touching the border are
   discarded, then each object gets a colour.

Main parameters:

```python
labels, result = edge_based_segmentation(
    img,
    threshold=0.12,        # strong edge level (0..1), lower -> more objects
    low_ratio=0.35,        # weak edge = threshold * low_ratio
    smooth_sigma=1.2,      # Gaussian smoothing before Sobel
    close_iterations=2,    # dilations used to close contour gaps
    min_area=300,          # ignore objects smaller than this (pixels)
    noise_area_ratio=0.002,# also ignore regions < 0.2% of the image
    discard_border=True,   # ignore regions touching the image border
)
```

`labels` is an `(H, W)` map with `0 = background`; `result` is a coloured
`uint8` RGB image ready to show or download.

## 2. KNN colour segmentation

`knn_color_segmentation(img)` pipeline:

1. Light Gaussian smoothing so single-pixel noise does not vote.
2. Sample the image colours (every `sample_step`-th pixel).
3. Give the sampled colours pseudo-labels with **k-means++**, then merge
   classes whose centres are almost identical (avoids splitting one colour
   into speckles).
4. Keep at most `max_train` samples as the KNN training set.
5. Classify **every** pixel with a distance-weighted vote of its `k`
   nearest neighbours in RGB space.
6. Majority (mode) filter + removal of tiny regions.

```python
labels, result = knn_color_segmentation(
    img,
    k=7,                  # neighbours used for the vote
    n_colors=5,           # k-means classes
    sample_step=5,        # colour sampling step
    max_train=500,        # training set size cap
    smooth_sigma=1.2,     # smoothing before classification
    merge_threshold=25.0, # merge classes closer than this RGB distance
    mode_size=3,          # majority filter size
    mode_rounds=2,        # majority filter passes
    min_area=400,         # remove regions smaller than this
)
```

It also accepts manual training colours (e.g. from clicks in the UI):

```python
# rows: R, G, B, class
seeds = np.array([[235, 235, 235, 0],   # background
                  [40, 70, 200, 1]],    # object
                 dtype=float)
labels, result = knn_color_segmentation(img, seeds=seeds, k=3)
```

## 3. One entry point for the web app

```python
from image_segmentation import segment_objects

# method="edges" or method="knn_color"; extra kwargs go to the algorithm
labels, result = segment_objects(img, method="edges", threshold=0.12)
```

Example Flask route:

```python
from io import BytesIO
import numpy as np
from PIL import Image
from flask import Flask, request, send_file
from image_segmentation import segment_objects

app = Flask(__name__)

@app.post("/apply")
def apply():
    file = request.files["image"]
    img = np.asarray(Image.open(file).convert("RGB"))   # RGB or gray input
    method = request.form.get("method", "edges")         # "edges" | "knn_color"
    _, result = segment_objects(img, method=method)

    buffer = BytesIO()
    Image.fromarray(result).save(buffer, format="PNG")
    buffer.seek(0)
    return send_file(buffer, mimetype="image/png",
                     download_name="segmentation.png")
```

The front-end only needs a dropdown with the two goals
("Separate objects using edges" and "Separate objects using colour"),
an upload field, an Apply button, the two images side by side and a download
button for the returned PNG.

## Notes

* Edge-based segmentation needs the object contour to be closed enough for
  the hole filling to work. It works very well on objects with a clear
  boundary (e.g. shapes on a plain background); on busy natural photos the
  threshold and `close_iterations` may need a small adjustment.
* KNN colour segmentation groups pixels by colour similarity, so it is the
  better choice when the object differs from the background in colour.
* All filters (Gaussian, Sobel, morphology, hole filling, connected
  components, k-means, KNN, mode filter) are implemented inside
  `image_segmentation.py`; only `numpy` is used for the maths.
