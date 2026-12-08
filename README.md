# Pen-on-paper model API (STGAN, Uformer-B, ConditionalUNet)

FastAPI app for Render: the three models plus the web page (`frontend/`), served together
from one Render web service. Open the service URL and the page loads.

## Folder layout

```
pen-model-api/
├── app.py                     # the API (all 3 models) + serves frontend/ at "/"
├── frontend/                  # the web page: index.html, style.css, app.js, config.js
├── requirements.txt           # CPU-only PyTorch
├── render.yaml                # Render settings
├── .gitattributes             # Git LFS for the weight files
└── models/
    ├── stgan/      stgan.py, generator_0350.pt          (from STGAN_handoff.zip)
    ├── cunet/      cunet_model.py*, inference.py*, preprocessing.py, composition.py, model.pkl
    │                                                     (from pen_on_paper_application_package.zip)
    └── uformer/    train_uformer.py, pen_demo.py, pen_masks.py, paper_detection.py,
                    build_pairs.py, best.pth              (from TransformerModel_Uformer.zip;
                                                           best.pth is runs/Uformer_B_inpaint_v2/best.pth)
                    uformer_repo/model.py, LICENSE        (official Uformer, MIT licence)
```

`*` changed from the student's version: `model.py` was renamed to `cunet_model.py`, because the
official Uformer code also has a `model.py` and the two clash in one app. The demo lines at the
bottom of that file were removed, and `inference.py` imports `cunet_model`.

Not needed on the server: `best_model.pth` (same weights as `model.pkl`), training scripts,
notebooks, figures, results, `.docx` files, the SAM checkpoint.

## Weight files (put these in before pushing)

| File | Size | Goes in |
|---|---|---|
| `generator_0350.pt` | 4 MB | `models/stgan/` |
| `model.pkl` | 20 MB | `models/cunet/` |
| `best.pth` | 205 MB | `models/uformer/` |

`best.pth` is over GitHub's 100 MB file limit, so use Git LFS (already set up in `.gitattributes`).

## Push to GitHub

```bash
git lfs install          # once per computer (install Git LFS first: https://git-lfs.com)
git init
git add .
git commit -m "Pen-on-paper model API"
git branch -M main
git remote add origin https://github.com/<you>/pen-model-api.git
git push -u origin main
```

Check on GitHub that `best.pth` shows "Stored with Git LFS" and is 205 MB.

## Deploy on Render

1. Render Dashboard → **New → Blueprint** → pick this repo. It reads `render.yaml`.
   (Or **New → Web Service**: build `pip install -r requirements.txt`,
   start `uvicorn app:app --host 0.0.0.0 --port $PORT`, env var `PYTHON_VERSION=3.11.11`.)
2. Plan: **Standard (1 CPU / 2 GB)** at minimum. The free plan (512 MB) runs out of memory.
3. When your frontend is deployed, set the env var `ALLOWED_ORIGINS` to its URL.
4. Open `https://<your-service>.onrender.com` for the web page, or `/docs` to try each endpoint.

## Endpoints

All POST endpoints take `multipart/form-data` with two files: `pen` and `paper`.

| Endpoint | Extra fields | Returns | Time on 1 CPU |
|---|---|---|---|
| `POST /stgan` | `shadow` (0–0.5, default 0.2) | PNG | < 1 s |
| `POST /uformer` | `angle` (deg), `size` (0–1, pen length / sheet), `dx`, `dy` (offset / sheet) | PNG | ~2 s (first call ~8 s, loads model) |
| `POST /cunet` | – | `{"job_id"}` | ~7–8 min (500 diffusion steps) |
| `GET /jobs/{id}` | – | status JSON | – |
| `GET /jobs/{id}/image` | – | PNG | – |
| `GET /health` | – | loaded models | – |

Errors come back as `{"detail": "..."}` with status 400 (bad image) or 422 (pen or paper not found).

## The web page

1. **Upload pen image / Upload paper image** open the file picker; the choice is shown in the
   purple box below (click the box to choose again). **Start generate** unlocks when both are chosen.
2. **Start generate** sends both images to all three models at once. Each result card fills in
   when its model finishes: STGAN and Uformer-B in seconds, ConditionalUNet after several minutes
   (the card shows the elapsed time).
3. On the results screen, the two purple preview buttons show the uploaded images. **Download
   result** saves `STGAN_result.png`, `ConditionalUNet_result.png` and `Uformer-B_result.png`
   (the browser may ask once to allow several downloads). **New images** goes back to the start.

Model names and limitation texts are in the `MODELS` list at the top of `frontend/app.js`.
To host the page somewhere else (e.g. a Render Static Site), set the API URL in
`frontend/config.js` and set `ALLOWED_ORIGINS` on the API service to the page's URL.

## Calling the API from other code

```js
const API = "https://<your-service>.onrender.com";

async function runModel(model, penFile, paperFile) {
  const form = new FormData();
  form.append("pen", penFile);
  form.append("paper", paperFile);

  if (model !== "cunet") {
    const r = await fetch(`${API}/${model}`, { method: "POST", body: form });
    if (!r.ok) throw new Error((await r.json()).detail);
    return URL.createObjectURL(await r.blob());          // use as <img src>
  }

  // ConditionalUNet is slow: submit, then poll.
  const { job_id } = await (await fetch(`${API}/cunet`, { method: "POST", body: form })).json();
  while (true) {
    await new Promise(res => setTimeout(res, 5000));
    const job = await (await fetch(`${API}/jobs/${job_id}`)).json();
    if (job.status === "error") throw new Error(job.error);
    if (job.status === "done") return `${API}${job.image_url}`;
  }
}
```

## Known limits

- **ConditionalUNet** takes minutes per image on CPU, and runs one job at a time. Jobs are kept
  in memory for 1 hour and are lost if the service restarts. Its output is 512 × 512 (the paper
  is resized to a square by the student's preprocessing). The step from predicted mask to pen
  position (mask centre) is glue code in `app.py`, because the package had no end-to-end
  script: confirm it with the student.
- **Uformer** runs without SAM, so the pen is cut out with classical detection. A transparent
  PNG pen works best.
- **STGAN** expects one white sheet on a darker surface.
- On Render's free/low plans the service sleeps when idle; the first request after that is slow.
