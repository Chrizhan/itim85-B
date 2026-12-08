"""
pen_masks.py - Pen segmentation masks for the pen-on-paper dataset.

Three modes, one per kind of photo:

  pen_on_paper  A pen lying on paper (PEN ON PAPER folder, or B shots of the tripod pairs
                when no A shot exists). The pen is found as an elongated region that differs
                from the locally estimated paper colour.
  pen_photo     A pen alone on a table (PEN folder). Same idea, the table is the background.
  pair          Tripod pairs: B = paper + pen, A = same paper without pen (--background-dir).
                A is aligned to B, the change between them is split into PEN and SHADOW.
                Writes a shadow mask as well (useful for the "near-pen" evaluation region).

Every mask is a 0/255 PNG at the ORIGINAL photo size, named <photo stem>.png.

Optional SAM refinement (better edges, much better on clear pen barrels):
  pip install torch segment-anything
  download sam_vit_b_01ec64.pth from https://github.com/facebookresearch/segment-anything
  add  --sam-checkpoint sam_vit_b_01ec64.pth
The classical mask's bounding box is used as SAM's box prompt.

Manual fixes: for photos the automatic step gets wrong, put a box around the pen in a CSV
  filename,x0,y0,x1,y1        (original-photo pixels)
and pass --boxes boxes.csv. With SAM the box becomes the prompt; without SAM the
classical search is limited to that box.

Re-running is safe: reviewed, usable, notes columns in the existing CSV are kept.

Usage:
  python pen_masks.py --mode pen_on_paper --images "PEN ON PAPER" --out-dir PEN_MASKS/pen_on_paper
  python pen_masks.py --mode pen_photo    --images PEN             --out-dir PEN_MASKS/pen_cutouts
  python pen_masks.py --mode pair --images PAIRS_RAW/B_pen --background-dir PAIRS_RAW/A_paper \
                      --out-dir PEN_MASKS/pairs

Requires: pip install opencv-python numpy
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png"}
WORK_SIZE = 1000          # longest side used for the classical search
BG_KERNEL = 61            # median-blur size that "erases" the pen to estimate the background
DEV_THRESH = 18.0         # colour difference (Lab) that counts as "not background"
DIFF_THRESH = 12.0        # pair mode: colour change between A and B
MIN_ELONGATION = 3.0      # long side / short side of a pen
MIN_AREA_RATIO = 0.0015   # smallest plausible pen (share of frame)
MAX_AREA_RATIO = 0.25     # largest plausible pen
BORDER_PX = 3             # a mask this close to the frame edge is "touching the border"
MANUAL_COLS = ("reviewed", "usable", "notes")

FIELDS = [
    "filename", "mode", "method", "status",
    "cx", "cy", "length_px", "width_px", "angle_deg", "elongation", "area_ratio",
    "shadow_area_ratio", "touches_border",
    "needs_review", "reviewed", "usable", "notes",
]


# ----------------------------------------------------------------- helpers ---

def downscale(img):
    h, w = img.shape[:2]
    scale = min(1.0, WORK_SIZE / max(h, w))
    if scale == 1.0:
        return img.copy(), 1.0
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA), scale


def to_lab(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)


def rect_stats(contour):
    """Centre, length, width, angle (0-180, along the pen) and elongation."""
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(contour)
    length, width = max(rw, rh), max(min(rw, rh), 1.0)
    if rw < rh:
        ang += 90.0
    return cx, cy, length, width, ang % 180.0, length / width


def pick_pen(mask, frame_area):
    """Pick the most pen-like blob: elongated, plausible size. Returns (contour, elongated?)."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_score, fallback = None, 0.0, None
    for c in contours:
        area = cv2.contourArea(c)
        if not (MIN_AREA_RATIO * frame_area <= area <= MAX_AREA_RATIO * frame_area):
            continue
        elong = rect_stats(c)[5]
        if fallback is None or area > cv2.contourArea(fallback):
            fallback = c
        if elong >= MIN_ELONGATION:
            score = area * min(elong, 15.0)
            if score > best_score:
                best, best_score = c, score
    return (best, True) if best is not None else (fallback, False)


def clean(mask, close_px=9):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)


def deviation_from_background(small):
    """Lab distance between each pixel and a locally estimated background (pen erased)."""
    bg = cv2.medianBlur(small, BG_KERNEL)
    return np.linalg.norm(to_lab(small) - to_lab(bg), axis=2), bg


def paper_region(small):
    """Bright sheet on the dark floor: largest Otsu blob, convex hull, slightly enlarged."""
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi = np.zeros_like(gray)
    if contours:
        cv2.fillPoly(roi, [cv2.convexHull(max(contours, key=cv2.contourArea))], 255)
        roi = cv2.dilate(roi, np.ones((15, 15), np.uint8))
    else:
        roi[:] = 255
    return roi


# ---------------------------------------------------------- classical modes ---

def classical_single(small, mode, box_small=None):
    """pen_on_paper / pen_photo: returns candidate mask (small size)."""
    dev, bg = deviation_from_background(small)
    cand = (dev > DEV_THRESH).astype(np.uint8) * 255
    if mode == "pen_on_paper":
        cand &= paper_region(small)
        # ignore spots where the "background" is the dark floor, not paper
        bg_gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
        cand[bg_gray < 110] = 0
    else:
        cand[:BORDER_PX * 4, :] = 0  # frame edges often hold table edges/shadows
        cand[-BORDER_PX * 4:, :] = 0
        cand[:, :BORDER_PX * 4] = 0
        cand[:, -BORDER_PX * 4:] = 0
    if box_small is not None:
        x0, y0, x1, y1 = box_small
        keep = np.zeros_like(cand)
        keep[y0:y1, x0:x1] = 255
        cand &= keep
    return clean(cand)


def align_background(a_small, b_small):
    """Align the A shot (no pen) to the B shot; tripods still drift a little."""
    ga = cv2.cvtColor(a_small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b_small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(gb, ga, warp, cv2.MOTION_EUCLIDEAN,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), None, 5)
        aligned = cv2.warpAffine(a_small, warp, (b_small.shape[1], b_small.shape[0]),
                                 flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        return aligned, True
    except cv2.error:
        return a_small, False


def classical_pair(b_small, a_small):
    """pair mode: returns (pen candidate mask, changed mask, aligned_ok)."""
    a_al, ok = align_background(a_small, b_small)
    la, lb = to_lab(a_al), to_lab(b_small)
    changed = (np.linalg.norm(lb - la, axis=2) > DIFF_THRESH).astype(np.uint8) * 255

    # shadow: darker, same colour, smooth.  pen: new colour, very dark, or new edges.
    l_ratio = (lb[..., 0] + 1) / (la[..., 0] + 1)
    chroma_change = np.linalg.norm(lb[..., 1:] - la[..., 1:], axis=2)
    grad = lambda img: cv2.magnitude(cv2.Sobel(img, cv2.CV_32F, 1, 0), cv2.Sobel(img, cv2.CV_32F, 0, 1))
    grad_gain = grad(lb[..., 0]) - grad(la[..., 0])
    shadow_like = (l_ratio < 0.97) & (l_ratio > 0.45) & (chroma_change < 6) & (grad_gain < 40)
    pen = (changed > 0) & ~shadow_like
    return clean(pen.astype(np.uint8) * 255), changed, ok


# --------------------------------------------------------------------- SAM ---

class SamRefiner:
    def __init__(self, checkpoint, model_type):
        import torch
        from segment_anything import SamPredictor, sam_model_registry
        device = "cuda" if torch.cuda.is_available() else "cpu"
        sam = sam_model_registry[model_type](checkpoint=checkpoint).to(device)
        self.predictor = SamPredictor(sam)

    def refine(self, img_bgr, box=None, seed=None):
        """Returns 0/255 mask or None.
        box  = (x0, y0, x1, y1) drawn by hand -> used as the prompt directly.
        seed = classical mask (often only the coloured cap of a clear pen) -> SAM is prompted
               with boxes grown along the seed's direction, and the LONGEST pen-shaped mask that
               still contains most of the seed wins. This recovers clear barrels."""
        h, w = img_bgr.shape[:2]
        self.predictor.set_image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        prompts = []
        if box is not None:
            prompts.append((np.array(box, np.float32), None))
        if seed is not None:
            contours, _ = cv2.findContours(seed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            (cx, cy), (rw, rh), ang = cv2.minAreaRect(max(contours, key=cv2.contourArea))
            length, width = max(rw, rh), max(min(rw, rh), 1.0)
            if rw < rh:
                ang += 90.0
            point = np.array([[cx, cy]], np.float32)
            prompts.append((None, point))
            for grow in (1.2, 3.0, 6.0, 10.0):  # the cap can be 1/10 of the pen
                pts = cv2.boxPoints(((cx, cy), (length * grow, width * 3.0), ang))
                x0, y0 = np.clip(pts.min(axis=0), 0, [w - 1, h - 1])
                x1, y1 = np.clip(pts.max(axis=0), 0, [w - 1, h - 1])
                prompts.append((np.array([x0, y0, x1, y1], np.float32), point))
        seed_area = cv2.countNonZero(seed) if seed is not None else 0

        best, best_len = None, 0.0
        for bx, pt in prompts:
            kwargs = {"multimask_output": True}
            if bx is not None:
                kwargs["box"] = bx
            if pt is not None:
                kwargs.update(point_coords=pt, point_labels=np.array([1]))
            masks, _, _ = self.predictor.predict(**kwargs)
            for m in masks:
                m = m.astype(np.uint8) * 255
                c, elongated = pick_pen(m, h * w)
                if c is None or not elongated:
                    continue
                cand = np.zeros_like(m)
                cv2.drawContours(cand, [c], -1, 255, cv2.FILLED)
                if seed is not None and cv2.countNonZero(cand & seed) < 0.6 * seed_area:
                    continue  # must contain the part the classical step found
                length = rect_stats(c)[2]
                if length > best_len:
                    best, best_len = cand, length
        return best


# -------------------------------------------------------------------- main ---

def load_boxes(path):
    if path is None:
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r["filename"]: tuple(int(float(r[k])) for k in ("x0", "y0", "x1", "y1"))
                for r in csv.DictReader(f)}


def load_existing(path):
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r["filename"]: r for r in csv.DictReader(f)}


def find_background(bg_dir, name):
    p = bg_dir / name
    if p.exists():
        return p
    for ext in IMG_EXTS:
        q = bg_dir / (Path(name).stem + ext)
        if q.exists():
            return q
    return None


def save_overlay(img, pen, shadow, path):
    small, _ = downscale(img)
    size = (small.shape[1], small.shape[0])
    vis = small.copy()
    if shadow is not None:
        s = cv2.resize(shadow, size, interpolation=cv2.INTER_NEAREST) > 0
        vis[s] = (0.5 * vis[s] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
    if pen is not None:
        p = cv2.resize(pen, size, interpolation=cv2.INTER_NEAREST)
        contours, _ = cv2.findContours(p, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (0, 255, 0), 2)
    cv2.imwrite(str(path), vis)


def process(path, args, sam, boxes, bg_dir):
    img = cv2.imread(str(path))
    if img is None:
        return {"status": "UNREADABLE", "method": "none"}, None, None
    h, w = img.shape[:2]
    small, scale = downscale(img)
    frame_area = small.shape[0] * small.shape[1]
    box = boxes.get(path.name)
    box_small = tuple(int(v * scale) for v in box) if box else None

    changed = None
    if args.mode == "pair":
        bg_path = find_background(bg_dir, path.name)
        if bg_path is None:
            return {"status": "NO_BACKGROUND_SHOT", "method": "none"}, None, None
        a = cv2.imread(str(bg_path))
        a_small = cv2.resize(a, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA)
        cand, changed, aligned = classical_pair(small, a_small)
        if box_small is not None:
            x0, y0, x1, y1 = box_small
            keep = np.zeros_like(cand)
            keep[y0:y1, x0:x1] = 255
            cand &= keep
    else:
        cand = classical_single(small, args.mode, box_small)
        aligned = True

    contour, elongated = pick_pen(cand, frame_area)
    method = "classical" if not box else "classical_box"
    pen_full = None
    if contour is not None:
        hull = cv2.convexHull(contour)  # fills the see-through part of clear barrels
        pen_full = np.zeros((h, w), np.uint8)
        cv2.fillPoly(pen_full, [np.round(hull.astype(np.float32) / scale).astype(np.int32)], 255)

    if sam is not None and (pen_full is not None or box):
        refined = sam.refine(img, box=box, seed=pen_full if not box else None)
        if refined is not None:
            pen_full = refined
            method = "sam_box" if box else "sam"
            elongated = True

    if pen_full is None:
        return {"status": "NO_PEN_FOUND", "method": method}, None, None

    contours, _ = cv2.findContours(pen_full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(contours, key=cv2.contourArea)
    cx, cy, length, width, angle, elong = rect_stats(c)
    x, y, bw, bh = cv2.boundingRect(c)
    touches = x <= BORDER_PX or y <= BORDER_PX or x + bw >= w - BORDER_PX or y + bh >= h - BORDER_PX
    area_ratio = cv2.countNonZero(pen_full) / (h * w)

    shadow_full, shadow_ratio = None, ""
    if changed is not None:
        changed_full = cv2.resize(changed, (w, h), interpolation=cv2.INTER_NEAREST)
        near_pen = cv2.dilate(pen_full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(width * 4) | 1,) * 2))
        shadow_full = changed_full & near_pen & cv2.bitwise_not(cv2.dilate(pen_full, np.ones((5, 5), np.uint8)))
        shadow_ratio = round(cv2.countNonZero(shadow_full) / (h * w), 5)

    needs_review = (not elongated) or touches or not aligned or method.startswith("classical")
    row = {
        "status": "OK" if elongated else "NOT_ELONGATED", "method": method,
        "cx": round(cx, 1), "cy": round(cy, 1), "length_px": round(length, 1), "width_px": round(width, 1),
        "angle_deg": round(angle, 1), "elongation": round(elong, 2), "area_ratio": round(area_ratio, 5),
        "shadow_area_ratio": shadow_ratio, "touches_border": "yes" if touches else "no",
        "needs_review": "yes" if needs_review else "no",
    }
    if not aligned:
        row["status"] = "ALIGNMENT_FAILED"
    return row, pen_full, shadow_full


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["pen_on_paper", "pen_photo", "pair"])
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path, help="gets masks/, overlays/, shadows/ and pen_masks.csv")
    ap.add_argument("--background-dir", type=Path, help="pair mode: folder of A shots (same filenames as B)")
    ap.add_argument("--boxes", type=Path, help="optional CSV filename,x0,y0,x1,y1 for manual fixes")
    ap.add_argument("--sam-checkpoint", type=str, help="optional SAM checkpoint for refinement")
    ap.add_argument("--sam-model", default="vit_b", choices=["vit_b", "vit_l", "vit_h"])
    args = ap.parse_args()

    if args.mode == "pair" and args.background_dir is None:
        ap.error("--mode pair needs --background-dir")
    images = sorted(p for p in args.images.iterdir() if p.suffix.lower() in IMG_EXTS)
    if not images:
        raise SystemExit(f"No images found in {args.images}")

    masks_dir, ov_dir = args.out_dir / "masks", args.out_dir / "overlays"
    shadows_dir = args.out_dir / "shadows"
    for d in (masks_dir, ov_dir) + ((shadows_dir,) if args.mode == "pair" else ()):
        d.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "pen_masks.csv"

    sam = SamRefiner(args.sam_checkpoint, args.sam_model) if args.sam_checkpoint else None
    boxes = load_boxes(args.boxes)
    old = load_existing(csv_path)

    rows = []
    for p in images:
        result, pen, shadow = process(p, args, sam, boxes, args.background_dir)
        row = {k: "" for k in FIELDS}
        row.update(filename=p.name, mode=args.mode, needs_review="yes")
        row.update(result)
        prev = old.get(p.name, {})
        for col in MANUAL_COLS:
            row[col] = prev.get(col, "")
        row["reviewed"] = row["reviewed"] or "no"
        if pen is not None:
            cv2.imwrite(str(masks_dir / (p.stem + ".png")), pen)
            if shadow is not None:
                cv2.imwrite(str(shadows_dir / (p.stem + ".png")), shadow)
            save_overlay(cv2.imread(str(p)), pen, shadow, ov_dir / (p.stem + "_overlay.jpg"))
        rows.append(row)
        print(f'{p.name:35s} {row["status"]:18s} {row["method"]:14s} review={row["needs_review"]}')

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    n_ok = sum(r["status"] == "OK" for r in rows)
    print(f"\n{len(rows)} images -> {csv_path}")
    print(f"OK: {n_ok}   needs review: {sum(r['needs_review'] == 'yes' for r in rows)}")


if __name__ == "__main__":
    main()
