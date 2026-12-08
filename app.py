"""
Pen-on-paper model API: STGAN, Uformer-B and ConditionalUNet behind one FastAPI app.

Endpoints (all take multipart/form-data with two image files: `pen` and `paper`):
  POST /stgan          -> PNG image (fast, < 1 s)
  POST /uformer        -> PNG image (about 2 s on CPU)
  POST /cunet          -> {"job_id": ...}   (slow: 500 diffusion steps, minutes on CPU)
  GET  /jobs/{job_id}  -> {"status": "queued"|"running"|"done"|"error", ...}
  GET  /jobs/{job_id}/image -> PNG image when done
  GET  /health         -> which models are loaded
  GET  /               -> the web page (frontend/)

Models are loaded on first use, so the service starts quickly and uses less memory
until a model is actually requested.
"""

import io
import logging
import os
import traceback
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
for sub in ("stgan", "cunet", "uformer"):
    sys.path.insert(0, str(MODELS / sub))

# Render instances have few CPUs; more threads than cores only slows things down.
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))

MAX_UPLOAD_MB = 15
log = logging.getLogger("pen-model-api")

WEIGHTS = {
    "stgan": MODELS / "stgan" / "generator_0350.pt",
    "cunet": MODELS / "cunet" / "model.pkl",
    "uformer": MODELS / "uformer" / "best.pth",
}


def check_weights(name):
    """Clear message if a weight file is missing or is only a Git LFS pointer."""
    path = WEIGHTS[name]
    if not path.exists():
        raise HTTPException(500, f"Weight file missing on the server: models/{name}/{path.name}. "
                                 "Add it to the repo (with Git LFS) and redeploy.")
    if path.stat().st_size < 1_000_000:
        raise HTTPException(500, f"models/{name}/{path.name} is a Git LFS pointer, not the real file "
                                 f"({path.stat().st_size} bytes). Run 'git lfs install', "
                                 f"'git lfs push --all origin', then redeploy.")


def run_safely(name, fn):
    """Run model code; turn unexpected errors into a readable message and log the traceback."""
    try:
        return fn()
    except HTTPException:
        raise
    except MemoryError:
        raise HTTPException(500, f"{name}: the server ran out of memory. Use a larger Render plan.")
    except Exception as e:
        log.error("%s failed:\n%s", name, traceback.format_exc())
        raise HTTPException(500, f"{name} error: {type(e).__name__}: {e}")

app = FastAPI(title="Pen-on-paper model API")
app.add_middleware(
    CORSMiddleware,
    # Set ALLOWED_ORIGINS on Render to your frontend URL, e.g. https://my-frontend.onrender.com
    allow_origins=os.environ.get("ALLOWED_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)

_locks = {name: threading.Lock() for name in ("stgan", "uformer", "cunet")}
_models = {}


# ------------------------------------------------------------------ helpers ---

async def read_upload(f: UploadFile) -> bytes:
    data = await f.read()
    if not data:
        raise HTTPException(400, f"'{f.filename}' is empty")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"'{f.filename}' is larger than {MAX_UPLOAD_MB} MB")
    return data


def open_image(data: bytes, mode="RGB") -> Image.Image:
    try:
        im = Image.open(io.BytesIO(data))
        return ImageOps.exif_transpose(im).convert(mode)
    except Exception:
        raise HTTPException(400, "Could not read the image. Use PNG or JPEG.")


def png_response(img: Image.Image, headers=None) -> Response:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(buf.getvalue(), media_type="image/png", headers=headers or {})


# ------------------------------------------------------------------- STGAN ---

@app.post("/stgan")
async def run_stgan(pen: UploadFile = File(...), paper: UploadFile = File(...),
                    shadow: float = Form(0.2)):
    import stgan
    pen_b, paper_b = await read_upload(pen), await read_upload(paper)
    open_image(pen_b), open_image(paper_b)  # reject non-images with a clear 400
    def work():
        with _locks["stgan"]:
            _models["stgan"] = True
            try:
                return stgan.predict(io.BytesIO(pen_b), io.BytesIO(paper_b), shadow=shadow)
            except (AssertionError, ValueError) as e:
                raise HTTPException(422, str(e) or "Could not find the pen or the paper.")

    check_weights("stgan")
    image, info, _mask = await run_in_threadpool(run_safely, "STGAN", work)
    return png_response(image, {"X-Model-Info": str(info["method"])})


# ----------------------------------------------------------------- Uformer ---

def get_uformer():
    if "uformer" not in _models:
        import pen_demo
        check_weights("uformer")
        weights = WEIGHTS["uformer"]
        # No SAM checkpoint: the demo falls back to classical pen detection.
        _models["uformer"] = pen_demo.Demo(str(weights), str(MODELS / "uformer" / "uformer_repo"))
    return _models["uformer"]


@app.post("/uformer")
async def run_uformer(pen: UploadFile = File(...), paper: UploadFile = File(...),
                      angle: float = Form(0.0), size: float = Form(0.5),
                      dx: float = Form(0.0), dy: float = Form(0.0)):
    pen_rgba = np.array(open_image(await read_upload(pen), "RGBA"))
    paper_rgb = np.array(open_image(await read_upload(paper), "RGB"))
    pen_bgr = cv2.cvtColor(pen_rgba[..., :3], cv2.COLOR_RGB2BGR)
    paper_bgr = cv2.cvtColor(paper_rgb, cv2.COLOR_RGB2BGR)
    alpha = pen_rgba[..., 3] if (pen_rgba[..., 3] < 255).any() else None
    def work():
        with _locks["uformer"]:
            demo = get_uformer()
            try:
                return demo.run(pen_bgr, paper_bgr, angle=angle, size=size, dx=dx, dy=dy, pen_alpha=alpha)
            except ValueError as e:
                raise HTTPException(422, str(e))

    out = await run_in_threadpool(run_safely, "Uformer-B", work)
    result = Image.fromarray(cv2.cvtColor(out["uformer"], cv2.COLOR_BGR2RGB))
    return png_response(result, {"X-Model-Seconds": f"{out['model_seconds']:.2f}"})


# --------------------------------------------------------- ConditionalUNet ---

_executor = ThreadPoolExecutor(max_workers=1)  # one diffusion job at a time
_jobs = {}
JOB_TTL_SECONDS = 3600


def get_cunet():
    if "cunet" not in _models:
        check_weights("cunet")
        from inference import PenPlacementInference
        _models["cunet"] = PenPlacementInference(str(MODELS / "cunet" / "model.pkl"), device="cpu")
    return _models["cunet"]


def cunet_pipeline(job_id, pen_b, paper_b):
    """preprocess -> diffusion placement mask -> place pen at the mask -> composition.
    The student's package has no end-to-end script, so this glue follows their README:
    the model predicts WHERE the pen goes; composition.py draws the pen and shadow."""
    from preprocessing import PenPaperPreprocessor
    from composition import compose_pen_on_paper
    job = _jobs[job_id]
    job["status"] = "running"
    try:
        with _locks["cunet"]:
            engine = get_cunet()
            prep = PenPaperPreprocessor(image_size=engine.image_size, device="cpu")
            paper = prep.load_paper(Image.open(io.BytesIO(paper_b)))
            pen = prep.load_pen(Image.open(io.BytesIO(pen_b)))
            condition, position, pen, _, _ = prep.prepare_condition(paper, pen)
            mask = engine.predict_mask(condition)[0, 0].numpy()
        # Use the predicted mask's centre as the pen's position (fallback: initial centre).
        ys, xs = np.nonzero(mask > 0.5)
        if len(xs):
            x = int(np.clip(xs.mean() - pen.width / 2, 0, engine.image_size - pen.width))
            y = int(np.clip(ys.mean() - pen.height / 2, 0, engine.image_size - pen.height))
            position = (x, y)
        job["image"] = compose_pen_on_paper(paper, pen, position)
        job["mask_pixels"] = int(len(xs))
        job["status"] = "done"
    except HTTPException as e:
        job["status"], job["error"] = "error", e.detail
    except Exception as e:
        log.error("ConditionalUNet failed:\n%s", traceback.format_exc())
        job["status"], job["error"] = "error", f"{type(e).__name__}: {e}"
    finally:
        job["finished"] = time.time()


def _cleanup_jobs():
    now = time.time()
    for jid in [j for j, v in _jobs.items() if v.get("finished") and now - v["finished"] > JOB_TTL_SECONDS]:
        _jobs.pop(jid, None)


@app.post("/cunet")
async def run_cunet(pen: UploadFile = File(...), paper: UploadFile = File(...)):
    _cleanup_jobs()
    pen_b, paper_b = await read_upload(pen), await read_upload(paper)
    open_image(pen_b), open_image(paper_b)  # reject non-images before queuing
    job_id = uuid.uuid4().hex
    _jobs[job_id] = {"status": "queued", "created": time.time()}
    _executor.submit(cunet_pipeline, job_id, pen_b, paper_b)
    return {"job_id": job_id, "poll": f"/jobs/{job_id}"}


@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown or expired job")
    info = {k: v for k, v in job.items() if k != "image"}
    if job["status"] == "done":
        info["image_url"] = f"/jobs/{job_id}/image"
    return info


@app.get("/jobs/{job_id}/image")
def job_image(job_id: str):
    job = _jobs.get(job_id)
    if job is None or job["status"] != "done":
        raise HTTPException(404, "Result not ready")
    return png_response(job["image"])


# ------------------------------------------------------------------ status ---

@app.get("/health")
def health():
    files = {}
    for name, path in WEIGHTS.items():
        size = path.stat().st_size if path.exists() else None
        files[name] = ("MISSING" if size is None else
                       f"LFS POINTER ONLY ({size} bytes)" if size < 1_000_000 else
                       f"ok ({size / 1e6:.1f} MB)")
    return JSONResponse({"ok": True, "loaded": sorted(_models), "weights": files})


# ---------------------------------------------------------------- frontend ---
# Serves frontend/index.html at "/". Registered last so the API routes above win.
app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
