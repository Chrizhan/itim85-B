"""
paper_detection.py - Paper outline detection + metadata CSV for the pen-on-paper dataset.

Writes one row per image with:
  filename, device, capture_time, session_id, burst_id, status, method,
  x1,y1,x2,y2,x3,y3,x4,y4  (corners in ORIGINAL image pixels: TL, TR, BR, BL),
  area_ratio, img_w, img_h, needs_review, reviewed, usable, split, notes

Detection order (first success wins):
  1. quad            - contour approximated to exactly 4 corners (strict, like the old script)
  2. grabcut_rect    - existing GrabCut mask (PAPER_GRABCUT_REFINED) -> largest blob -> rotated rectangle
  3. threshold_rect  - Otsu threshold (white paper on dark floor) -> largest blob -> rotated rectangle
  4. none            - nothing found; must be fixed by hand

Re-running is safe: manual columns (reviewed, usable, notes) and a hand-set split
are kept from the existing CSV, matched by filename.

Usage:
  python paper_detection.py --images PAPER --out paper_detection_summary.csv
  python paper_detection.py --images PAPER --grabcut PAPER_GRABCUT_REFINED \
         --overlays PAPER_QUAD_REVIEW_V2 --out paper_detection_summary.csv

Requires: pip install opencv-python numpy
"""

import argparse
import csv
import random
import re
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png"}
WORK_SIZE = 1000            # longest side used for detection (speed); corners are scaled back
MIN_AREA_RATIO = 0.05       # ignore blobs smaller than this share of the frame
MAX_AREA_RATIO = 0.95       # a "paper" covering the whole frame is a false detection
REVIEW_AREA_RATIO = 0.20    # detections smaller than this are flagged for review
MIN_PAPER_BRIGHTNESS = 120  # mean gray level (0-255) inside the detected sheet
MIN_CONTRAST = 40           # sheet must be this much brighter than its surroundings
SESSION_GAP_MIN = 30        # new session if > 30 min between photos from the same device
BURST_GAP_SEC = 60          # new burst if > 60 s between photos (near-duplicates stay together)
SPLIT_RATIOS = (0.70, 0.15, 0.15)
MANUAL_COLS = ("reviewed", "usable", "notes")

FIELDS = [
    "filename", "device", "capture_time", "session_id", "burst_id",
    "status", "method",
    "x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4",
    "area_ratio", "img_w", "img_h",
    "needs_review", "reviewed", "usable", "split", "notes",
]

# Filename patterns seen in the dataset:
#   20261202_233508.jpg          -> phone_a
#   IMG_20261202_150740_430.jpg  -> phone_b
PATTERNS = [
    (re.compile(r"^IMG_(\d{8})_(\d{6})(?:_\d+)?$"), "phone_b"),
    (re.compile(r"^(\d{8})_(\d{6})$"), "phone_a"),
]


# ---------------------------------------------------------------- metadata ---

def parse_name(stem):
    """Return (device, datetime or None) from the filename."""
    for pattern, device in PATTERNS:
        m = pattern.match(stem)
        if m:
            try:
                return device, datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
            except ValueError:
                return device, None
    return "unknown", None


def assign_sessions_and_bursts(rows):
    """Group photos by device and time gaps. Rows without a timestamp get their own group."""
    by_device = {}
    for r in rows:
        by_device.setdefault(r["device"], []).append(r)

    for device, items in by_device.items():
        timed = sorted((r for r in items if r["_dt"]), key=lambda r: r["_dt"])
        untimed = [r for r in items if not r["_dt"]]
        s_idx, b_idx, prev = 0, 0, None
        for r in timed:
            if prev is not None:
                gap = (r["_dt"] - prev).total_seconds()
                if gap > SESSION_GAP_MIN * 60:
                    s_idx += 1
                if gap > BURST_GAP_SEC:
                    b_idx += 1
            r["session_id"] = f"{device}_s{s_idx:02d}"
            r["burst_id"] = f"{device}_b{b_idx:03d}"
            prev = r["_dt"]
        for i, r in enumerate(untimed):
            r["session_id"] = f"{device}_nodate"
            r["burst_id"] = f"{device}_nodate{i:03d}"


def assign_splits(rows, seed):
    """Whole bursts go to one split, so near-duplicate shots never leak across splits.
    Rows that already have a split in the old CSV keep it."""
    bursts = sorted({r["burst_id"] for r in rows if not r.get("split")})
    random.Random(seed).shuffle(bursts)
    n = len(bursts)
    n_train = round(n * SPLIT_RATIOS[0])
    n_val = round(n * SPLIT_RATIOS[1])
    mapping = {}
    for i, b in enumerate(bursts):
        mapping[b] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    for r in rows:
        if not r.get("split"):
            r["split"] = mapping[r["burst_id"]]


# --------------------------------------------------------------- detection ---

def order_corners(pts):
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def looks_like_paper(gray, corners):
    """Reject regions that are not a bright sheet on a darker background
    (e.g. the whole frame, or a patch of floor)."""
    pts = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
    frame_area = gray.shape[0] * gray.shape[1]
    if cv2.contourArea(pts) > MAX_AREA_RATIO * frame_area:
        return False
    mask = np.zeros_like(gray)
    cv2.fillPoly(mask, [pts.astype(np.int32)], 255)
    inside = gray[mask > 0]
    outside = gray[mask == 0]
    if inside.size == 0 or outside.size == 0:
        return False
    return inside.mean() >= MIN_PAPER_BRIGHTNESS and inside.mean() - outside.mean() >= MIN_CONTRAST


def largest_blob(mask, frame_area):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= MIN_AREA_RATIO * frame_area]
    return max(contours, key=cv2.contourArea) if contours else None


def detect_quad(gray, frame_area):
    """Strict 4-corner detection (works on flat, unfolded sheets)."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    edges = cv2.dilate(cv2.Canny(blur, 50, 150), np.ones((3, 3), np.uint8), iterations=2)
    candidates = []
    for src in (thresh, edges):
        contours, _ = cv2.findContours(src, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(c) < MIN_AREA_RATIO * frame_area:
                continue
            approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
            if len(approx) == 4 and cv2.isContourConvex(approx) and looks_like_paper(gray, approx):
                candidates.append(approx)
    return max(candidates, key=cv2.contourArea) if candidates else None


def rect_from_mask(mask, gray, frame_area):
    """Rotated bounding rectangle of the largest blob (tolerates creased edges)."""
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    blob = largest_blob(mask, frame_area)
    if blob is None:
        return None
    box = cv2.boxPoints(cv2.minAreaRect(blob))
    return box if looks_like_paper(gray, box) else None


def load_grabcut_mask(grabcut_dir, stem, size):
    if grabcut_dir is None:
        return None
    for ext in (".png", ".jpg", ".jpeg"):
        for name in (stem + ext, stem + "_mask" + ext):
            p = grabcut_dir / name
            if p.exists():
                m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if m is None:
                    return None
                m = cv2.resize(m, size, interpolation=cv2.INTER_NEAREST)
                _, m = cv2.threshold(m, 127, 255, cv2.THRESH_BINARY)
                return m
    return None


def detect(image_path, grabcut_dir):
    img = cv2.imread(str(image_path))  # applies EXIF rotation, like a photo viewer
    if img is None:
        return None
    h, w = img.shape[:2]
    scale = WORK_SIZE / max(h, w)
    small = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    frame_area = small.shape[0] * small.shape[1]

    method, corners = "none", None
    quad = detect_quad(gray, frame_area)
    if quad is not None:
        method, corners = "quad", quad
    else:
        gc = load_grabcut_mask(grabcut_dir, image_path.stem, (small.shape[1], small.shape[0]))
        if gc is not None:
            corners = rect_from_mask(gc, gray, frame_area)
            method = "grabcut_rect" if corners is not None else "none"
        if corners is None:
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            corners = rect_from_mask(thresh, gray, frame_area)
            method = "threshold_rect" if corners is not None else "none"

    result = {"img_w": w, "img_h": h, "method": method, "_small": small, "_scale": scale}
    if corners is None:
        result.update(status="NO_PAPER_FOUND", area_ratio=0.0, corners=None)
        return result

    corners = order_corners(corners)
    area_ratio = float(cv2.contourArea(corners)) / frame_area
    result.update(
        status="QUADRILATERAL_FOUND" if method == "quad" else "RECT_ESTIMATED",
        area_ratio=round(area_ratio, 4),
        corners=corners / scale,  # back to original pixel coordinates
    )
    return result


def save_overlay(result, out_path):
    vis = result["_small"].copy()
    label = f'{result["method"]}  area={result["area_ratio"]}'
    if result["corners"] is not None:
        pts = (result["corners"] * result["_scale"]).astype(np.int32)
        cv2.polylines(vis, [pts], True, (0, 255, 0), 3)
        for i, (x, y) in enumerate(pts):
            cv2.putText(vis, "TL TR BR BL".split()[i], (int(x) + 5, int(y) + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(vis, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.imwrite(str(out_path), vis)


# -------------------------------------------------------------------- main ---

def load_existing(csv_path):
    if not csv_path.exists():
        return {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        return {r["filename"]: r for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, type=Path, help="folder of paper photos (e.g. PAPER)")
    ap.add_argument("--out", default=Path("paper_detection_summary.csv"), type=Path)
    ap.add_argument("--grabcut", type=Path, default=None, help="optional GrabCut mask folder (same file stems)")
    ap.add_argument("--overlays", type=Path, default=None, help="optional folder for review images")
    ap.add_argument("--seed", type=int, default=42, help="seed for the burst-level split")
    args = ap.parse_args()

    images = sorted(p for p in args.images.iterdir() if p.suffix.lower() in IMG_EXTS)
    if not images:
        raise SystemExit(f"No images found in {args.images}")
    if args.overlays:
        args.overlays.mkdir(parents=True, exist_ok=True)

    old = load_existing(args.out)
    rows = []
    for p in images:
        device, dt = parse_name(p.stem)
        res = detect(p, args.grabcut)
        prev = old.get(p.name, {})
        row = {k: "" for k in FIELDS}
        row.update(filename=p.name, device=device, _dt=dt,
                   capture_time=dt.isoformat(sep=" ") if dt else "")
        if res is None:
            row.update(status="UNREADABLE", method="none", area_ratio=0.0, needs_review="yes")
        else:
            row.update(status=res["status"], method=res["method"], area_ratio=res["area_ratio"],
                       img_w=res["img_w"], img_h=res["img_h"])
            if res["corners"] is not None:
                for i, (x, y) in enumerate(res["corners"], start=1):
                    row[f"x{i}"], row[f"y{i}"] = round(float(x), 1), round(float(y), 1)
            flagged = res["method"] != "quad" or res["area_ratio"] < REVIEW_AREA_RATIO
            row["needs_review"] = "yes" if flagged else "no"
            if args.overlays:
                save_overlay(res, args.overlays / (p.stem + "_overlay.jpg"))
        for col in MANUAL_COLS:
            row[col] = prev.get(col, "")
        if not row["reviewed"]:
            row["reviewed"] = "no"
        if prev.get("split"):
            row["split"] = prev["split"]
        rows.append(row)
        print(f'{p.name:35s} {row["method"]:15s} area={row["area_ratio"]}  review={row["needs_review"]}')

    assign_sessions_and_bursts(rows)
    assign_splits(rows, args.seed)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    n = len(rows)
    by_method = {}
    for r in rows:
        by_method[r["method"]] = by_method.get(r["method"], 0) + 1
    print(f"\n{n} images -> {args.out}")
    print("methods:", by_method)
    print("needs review:", sum(r["needs_review"] == "yes" for r in rows))
    print("sessions:", len({r["session_id"] for r in rows}), " bursts:", len({r["burst_id"] for r in rows}))
    counts = {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")}
    print("splits:", counts)
    if 0 in counts.values():
        print("WARNING: a split is empty - too few bursts. Add photos or set 'split' by hand in the CSV.")


if __name__ == "__main__":
    main()
