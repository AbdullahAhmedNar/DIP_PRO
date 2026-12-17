# ImageLab — Digital Image Processing Studio

**Author:** Abdullah Ahmed Nar

A FastAPI web app for the image-processing project. Upload a JPG/PNG image,
pick the result you want from a dropdown, adjust the sliders and compare the
original with the result side by side. Every algorithm is written from
scratch with NumPy (no `cv2.Sobel`, `cv2.medianBlur`, `scipy.ndimage`, ...).

**Live demo:** [https://imagelab-dip-pro.vercel.app](https://imagelab-dip-pro.vercel.app)

## Setup and run

**Requirements:** Python 3.10 or newer (3.12 recommended), pip, and a browser.

### 1. Get the code

```bash
git clone https://github.com/AbdullahAhmedNar/DIP_PRO.git
cd DIP_PRO
```

(Or download the ZIP from GitHub and extract it.)

### 2. Create and activate a virtual environment (recommended)

Windows (PowerShell):

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

Windows (Command Prompt):

```bat
py -m venv .venv
.venv\Scripts\activate.bat
```

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install the dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start the web app

```bash
uvicorn main:app --reload
```

Open <http://127.0.0.1:8000> in the browser. Upload a JPG/PNG image, choose
the result you want, tune the sliders and click **Apply**. Stop the server
with `Ctrl+C`.

## Deploy on Vercel

The project is a FastAPI application and Vercel can detect its `main.py`
entry point and install packages from `requirements.txt`.

The project is deployed on Vercel Hobby and connected to the
[GitHub repository](https://github.com/AbdullahAhmedNar/DIP_PRO). Pushes to
`main` create a new deployment.

Vercel Functions accept request bodies up to 4.5 MB by default. To stay below
that limit, uploads are capped at 4 MiB on Vercel; local runs retain the 20 MB
limit. Hobby usage is subject to Vercel's current plan quotas and terms.

### Troubleshooting

* `ensurepip is not available` / `No module named venv` on Debian or Ubuntu:
  install the venv package first with `sudo apt install python3-venv`, then
  create the environment again.
* `uvicorn: command not found`: make sure the virtual environment is active,
  or run `python -m uvicorn main:app --reload`.
* Port 8000 is already in use: start with `uvicorn main:app --port 8001` and
  open <http://127.0.0.1:8001>.
* Use `python` or `python3` depending on your system (on Windows `py` works
  too).

## Project structure

| File | Purpose |
|---|---|
| `main.py` | FastAPI backend (upload endpoint, PNG response, static front-end) |
| `image_filters.py` | all filters, written from scratch with NumPy |
| `image_segmentation.py` | the two segmentation algorithms (edges + hole filling, KNN colour) and the shared low-level helpers |
| `frontend/index.html` | the whole front-end (HTML + CSS + JavaScript, no build step) |
| `tests/test_filters.py` | focused checks for contrast, histogram, FFT filters, Laplacian, and sharpening |
| `segmentation_demo.py` | command-line demo for the segmentation algorithms |
| `README_segmentation.md` | detailed description of the segmentation algorithms |

## Options in the web app

| User choice | Algorithm (implemented in `image_filters.py`) |
|---|---|
| Convert to grayscale | `0.299R + 0.587G + 0.114B` |
| Black & white (binary) | thresholding, slider `T` (default 128) |
| Brighter / darker | bias added and clipped to 0–255, slider −100…100 |
| Improve contrast | percentile contrast stretching, adjustable outlier clipping |
| Histogram equalization | grayscale histogram and cumulative-distribution lookup table |
| Fix a dark / bright image | gamma correction with a hand-built LUT, slider γ |
| Blur / smooth (average) | box filter, slider kernel size |
| Blur / smooth (Gaussian) | hand-built spatial Gaussian kernel, sliders size + σ |
| Remove noise | median filter (sliding window + NumPy median), slider window size |
| Frequency low-pass | Ideal, Gaussian, and Butterworth transfer masks applied with NumPy FFT |
| Frequency high-pass | Ideal and Gaussian high-frequency response, using NumPy FFT |
| Sharpen | Butterworth high-frequency emphasis, sliders cutoff / order / amount |
| Detect edges | Sobel gradients or a four-neighbour Laplacian, with threshold sliders |
| Separate objects (edges) | Sobel + hysteresis + dilation + **hole filling** + connected components, sliders threshold / min area / σ |
| Separate objects (colour KNN) | k-means++ pseudo-labels + **K-nearest-neighbours** vote, sliders k / classes / min area |

If a chosen filter needs grayscale (binary, edges, segmentation), the backend
converts the RGB input automatically. Grayscale images work everywhere too.

## Bonus features

* **Sliders** for every parameter (threshold, gamma, kernel size, σ, k, …).
* **Add noise** button (Gaussian or salt & pepper) so the noise-removal
  filters can be tested. Example: *Add noise → Remove noise (median)*.
* **Chaining**: every **Apply** runs on the latest result, so several filters
  can be applied one after the other. The “Applied chain” list shows the
  steps and **Reset** returns to the uploaded image.

Run the focused processing tests with:

```bash
python -m unittest discover -s tests -v
```

## API

| Method | URL | Description |
|---|---|---|
| `GET` | `/` | the web page |
| `GET` | `/api/health` | server status |
| `POST` | `/api/apply` | multipart form: `image`, `filter`, `params` (JSON) → PNG result |

Example:

```bash
curl -X POST http://127.0.0.1:8000/api/apply \
     -F image=@photo.jpg \
     -F filter=edges \
     -F 'params={"threshold": 15}' \
     --output result.png
```

Filter names: `grayscale`, `binary`, `brightness`, `contrast`,
`histogram_equalization`, `gamma`, `blur_average`, `blur_gaussian`, `median`,
`noise`, `frequency_ideal_lowpass`, `frequency_gaussian_lowpass`,
`frequency_butterworth_lowpass`, `frequency_ideal_highpass`,
`frequency_gaussian_highpass`, `sharpen_butterworth_highpass`, `edges`,
`laplacian`, `segment_edges`, `segment_knn`.

## Notes

* For responsiveness, images larger than 1280 px on the longest side are
  scaled down before processing; colour KNN segmentation uses a 900 px cap
  because its cost grows with the number of pixels.
* Edge-based object segmentation gives the best results when object
  outlines are clear; on busy photos, tune the edge threshold and the
  minimum object size.
* Frequency-domain cutoff sliders are measured in centered FFT bins. High-pass
  preview filters show a normalized edge response; Butterworth high-pass
  sharpening preserves the input image and boosts its high-frequency detail.
