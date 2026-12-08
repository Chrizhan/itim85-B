"""
build_pairs.py - Builds the SHARED training set (PAIRS_READY) used by the GAN, Diffusion
and Transformer models. Run it ONCE, upload the result, and every model reads the same files.

Output:
  PAIRS_READY/{train,val,test}/input/<id>.png    naive composite (what the app produces before the model)
  PAIRS_READY/{train,val,test}/mask/<id>.png     pen mask, 0/255
  PAIRS_READY/{train,val,test}/target/<id>.png   real photo (ground truth)
  PAIRS_READY/metadata.csv                       provenance of every file

Three modes:

  pairs    (the real dataset) tripod pairs: A = paper only, B = same paper + pen.
           input  = A (aligned to B) with B's pen pasted in and its colour/lighting changed
           target = B
           -> the model must add the contact shadow AND fix the lighting.

  inpaint  (the old dataset, no tripod pairs needed) uses PEN ON PAPER photos only.
           The pen AND the area around it (where its shadow is) are erased from the photo by
           inpainting, giving a pen-free paper. The real pen pixels are pasted back onto it,
           without the shadow, and their colour/lighting is changed.
           input  = erased paper + pasted pen (no shadow, wrong lighting)
           target = the original photo
           -> the model must add the contact shadow AND fix the lighting, like the pairs mode.
           Limit: the erased area is filled in, not photographed, so it can look smudged
           (especially on lined paper). State this in the paper.
           Also writes background/ (the erased paper) and pen/ (the pen cut-out, RGBA) for
           every pair, so placement models such as ST-GAN get the same test inputs.

  interim  (pipeline test while the tripod pairs are being shot) uses PEN ON PAPER photos only.
           input  = the photo with only the pen's colour/lighting changed
           target = the photo
           -> the shadow is already in the input, so this only teaches colour harmonization.
           Use it to check that training, evaluation and the app work end to end. Do NOT
           report it as the final result.

Pen colour/lighting change: random brightness, contrast, gamma and white-balance shift on the
pen pixels only, imitating a pen photographed under different light. Parameters are stored in
metadata.csv. Validation/test pairs get exactly one fixed change (seeded by the pair id), so
everyone's test set is byte-identical. Training pairs get --train-variants versions each; they
are augmentations of one original photo and must not be counted as extra collected images.

Shared test set: with --all-test every photo becomes a test case and the files go straight into
--out/{input,mask,target,...} (no train/val/test folders). Use it on NEW photos that no model
was trained on, so all three models are scored on the same unseen images.

Splits: whole capture bursts (photos < 60 s apart from the same phone) go to one split, so
near-duplicate shots never leak between train and test. To use a split the group agreed on
instead, pass --split-csv with columns filename,split.

Usage:
  python build_pairs.py --mode pairs --images PAIRS_RAW/B_pen --background-dir PAIRS_RAW/A_paper \
         --masks PEN_MASKS/pairs/masks --mask-csv PEN_MASKS/pairs/pen_masks.csv --out PAIRS_READY

  python build_pairs.py --mode interim --images "PEN ON PAPER" \
         --masks PEN_MASKS/pen_on_paper/masks --mask-csv PEN_MASKS/pen_on_paper/pen_masks.csv \
         --out PAIRS_READY_INTERIM

  python build_pairs.py --mode inpaint --images "PEN ON PAPER" \
         --masks PEN_MASKS/pen_on_paper/masks --mask-csv PEN_MASKS/pen_on_paper/pen_masks.csv \
         --out PAIRS_READY --preview 12

  python build_pairs.py --mode inpaint --all-test --images TEST_PEN_ON_PAPER          --masks PEN_MASKS/test/masks --mask-csv PEN_MASKS/test/pen_masks.csv --out TEST_SET

Requires: pip install opencv-python numpy
"""

import argparse
import csv
import hashlib
import random
import re
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png"}
SPLIT_RATIOS = (0.70, 0.15, 0.15)
BURST_GAP_SEC = 60
CROP_SCALE = 1.3          # crop side = pen length x this (keeps the pen large at 256 px)
MIN_CROP_FRAC = 0.35      # but never smaller than this share of the shorter photo side

PATTERNS = [
    (re.compile(r"^IMG_(\d{8})_(\d{6})(?:_\d+)?$"), "phone_b"),
    (re.compile(r"^(\d{8})_(\d{6})$"), "phone_a"),
]

META_FIELDS = [
    "pair_id", "split", "variant", "mode", "source_photo", "background_photo", "burst_id",
    "crop_x", "crop_y", "crop_side", "size",
    "gain", "contrast", "gamma", "wb_b", "wb_g", "wb_r", "aligned", "erase_radius",
]
MAX_ERASE_FRAC = 0.07     # inpaint mode: erase at most this share of the crop side around the pen
SHADOW_GROW = 1.5         # inpaint mode: erase this many pen widths around the pen (its shadow)


# ------------------------------------------------------------------ splits ---

def parse_name(stem):
    for pattern, device in PATTERNS:
        m = pattern.match(stem)
        if m:
            try:
                return device, datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
            except ValueError:
                pass
    return "unknown", None


def burst_ids(names):
    """Group photos into bursts by phone + time gap; undated photos get their own burst."""
    info = {n: parse_name(Path(n).stem) for n in names}
    out = {}
    for device in sorted({d for d, _ in info.values()}):
        timed = sorted((n for n, (d, t) in info.items() if d == device and t), key=lambda n: info[n][1])
        idx, prev = 0, None
        for n in timed:
            t = info[n][1]
            if prev is not None and (t - prev).total_seconds() > BURST_GAP_SEC:
                idx += 1
            out[n] = f"{device}_b{idx:03d}"
            prev = t
    for n, (d, t) in info.items():
        if t is None:
            out[n] = f"single_{Path(n).stem}"
    return out


def assign_splits(names, seed, split_csv, by="burst", ratios=SPLIT_RATIOS):
    bursts = burst_ids(names)
    groups_of = bursts if by == "burst" else {n: n for n in names}
    fixed = {}
    if split_csv:
        with open(split_csv, newline="", encoding="utf-8") as f:
            fixed = {r["filename"]: r["split"] for r in csv.DictReader(f)}
    groups = sorted({groups_of[n] for n in names if n not in fixed})
    random.Random(seed).shuffle(groups)
    n = len(groups)
    n_train, n_val = round(n * ratios[0]), round(n * ratios[1])
    if ratios[2] > 0 and n >= 3 and n - n_train - n_val < 1:
        n_train -= 1  # keep at least one test case
    gsplit = {g: "train" if i < n_train else "val" if i < n_train + n_val else "test"
              for i, g in enumerate(groups)}
    return {nm: fixed.get(nm) or gsplit[groups_of[nm]] for nm in names}, bursts


# ------------------------------------------------------------- image ops ---

def stable_seed(text):
    return int(hashlib.md5(text.encode()).hexdigest()[:8], 16)


def random_lighting(rng):
    """A plausible 'photographed elsewhere' lighting change."""
    return {
        "gain": rng.uniform(0.70, 1.30),
        "contrast": rng.uniform(0.80, 1.20),
        "gamma": rng.uniform(0.80, 1.25),
        "wb_b": rng.uniform(0.85, 1.15),
        "wb_g": rng.uniform(0.92, 1.08),
        "wb_r": rng.uniform(0.85, 1.15),
    }


def apply_lighting(img, mask, p):
    """Change colour/lighting of the masked pixels only."""
    x = img.astype(np.float32) / 255.0
    m = mask > 0
    pen = x[m]
    mean = pen.mean(axis=0, keepdims=True)
    pen = (pen - mean) * p["contrast"] + mean
    pen = pen * p["gain"] * np.array([p["wb_b"], p["wb_g"], p["wb_r"]], np.float32)
    pen = np.clip(pen, 0, 1) ** p["gamma"]
    x[m] = pen
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def align_to(a, b):
    """Align A (no pen) to B (pen) - tripods drift a little. Returns (aligned A, ok)."""
    scale = min(1.0, 1000 / max(b.shape[:2]))
    sm = lambda im: cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale).astype(np.float32)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(sm(b), sm(a), warp, cv2.MOTION_EUCLIDEAN,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), None, 5)
    except cv2.error:
        return a, False
    warp[:, 2] /= scale
    return cv2.warpAffine(a, warp, (b.shape[1], b.shape[0]), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE), True


def crop_box(mask):
    """Square crop centred on the pen."""
    h, w = mask.shape
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    (cx, cy), (rw, rh), _ = cv2.minAreaRect(max(contours, key=cv2.contourArea))
    side = int(min(min(h, w), max(max(rw, rh) * CROP_SCALE, MIN_CROP_FRAC * min(h, w))))
    x = int(np.clip(cx - side / 2, 0, w - side))
    y = int(np.clip(cy - side / 2, 0, h - side))
    return x, y, side


def erase_pen(img, mask, grow, seed):
    """Remove the pen and its shadow: inpaint the pen mask grown by `grow` pen widths, then add
    paper-like grain so the filled area is not unnaturally smooth. Returns (paper, radius)."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    _, (rw, rh), _ = cv2.minAreaRect(max(contours, key=cv2.contourArea))
    # capped: a too-wide mask would otherwise erase (and smear) a huge area
    radius = int(np.clip(grow * max(min(rw, rh), 1), 4, MAX_ERASE_FRAC * min(mask.shape)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    region = cv2.dilate(mask, kernel)
    paper = cv2.inpaint(img, region, 5, cv2.INPAINT_TELEA).astype(np.float32)
    ring = (cv2.dilate(region, kernel) > 0) & (region == 0)
    if ring.any():
        f = img.astype(np.float32)
        grain = f - cv2.GaussianBlur(f, (0, 0), 2)
        std = grain[ring].std(axis=0)
        noise = np.random.default_rng(seed).normal(0, 1, img.shape).astype(np.float32) * std
        paper[region > 0] += noise[region > 0]
    return np.clip(paper + 0.5, 0, 255).astype(np.uint8), radius


def crop_resize(img, box, size, nearest=False):
    x, y, s = box
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_AREA
    return cv2.resize(img[y:y + s, x:x + s], (size, size), interpolation=interp)


# -------------------------------------------------------------------- main ---

def load_usable(mask_csv, methods=None):
    """Use a photo only if its mask is usable:
    usable=yes (set by hand) always wins; usable=no always skips; otherwise the automatic
    status must be OK (NOT_ELONGATED / NO_PEN_FOUND / ALIGNMENT_FAILED masks are skipped)
    and, if `methods` is given, the mask must come from one of those methods (e.g. only SAM)."""
    if not mask_csv or not Path(mask_csv).exists():
        return None
    out = {}
    with open(mask_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            manual = r.get("usable", "").strip().lower()
            ok_method = methods is None or r.get("method") in methods
            out[r["filename"]] = manual == "yes" or (manual != "no" and r.get("status") == "OK" and ok_method)
    return out


def find_file(folder, stem):
    for ext in (".png", ".jpg", ".jpeg"):
        p = folder / (stem + ext)
        if p.exists():
            return p
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["pairs", "inpaint", "interim"])
    ap.add_argument("--images", required=True, type=Path, help="B shots (pairs) or PEN ON PAPER (inpaint, interim)")
    ap.add_argument("--background-dir", type=Path, help="pairs mode: A shots, same filenames as B")
    ap.add_argument("--masks", required=True, type=Path, help="pen masks from pen_masks.py (masks/ folder)")
    ap.add_argument("--mask-csv", type=Path, help="pen_masks.csv, to skip rows marked usable=no")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--train-variants", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split-csv", type=Path, help="optional fixed split: filename,split")
    ap.add_argument("--shadow-grow", type=float, default=SHADOW_GROW,
                    help="inpaint mode: erase this many pen widths around the pen")
    ap.add_argument("--mask-methods", default="",
                    help="only use masks made by these methods, e.g. sam,sam_box (default: any)")
    ap.add_argument("--split-by", choices=["burst", "photo"], default="burst",
                    help="burst: whole bursts per split (no near-duplicates across splits); "
                         "photo: single photos (use when there are few bursts and the real test "
                         "set is separate, e.g. TEST_SET)")
    ap.add_argument("--split-ratios", default=",".join(str(r) for r in SPLIT_RATIOS),
                    help="train,val,test shares, e.g. 0.85,0.10,0.05")
    ap.add_argument("--all-test", action="store_true",
                    help="every photo is a test case; write flat into --out (shared test set)")
    ap.add_argument("--preview", type=int, default=0,
                    help="save side-by-side input | target images for the first N test/val photos")
    args = ap.parse_args()
    if args.mode == "pairs" and not args.background_dir:
        ap.error("--mode pairs needs --background-dir")

    methods = set(args.mask_methods.split(",")) if args.mask_methods else None
    usable = load_usable(args.mask_csv, methods)
    photos = []
    for p in sorted(q for q in args.images.iterdir() if q.suffix.lower() in IMG_EXTS):
        if usable is not None and not usable.get(p.name, True):
            print(f"skip {p.name}: mask not usable (status, method or usable=no)")
            continue
        if find_file(args.masks, p.stem) is None:
            print(f"skip {p.name}: no mask")
            continue
        if args.mode == "pairs" and find_file(args.background_dir, p.stem) is None:
            print(f"skip {p.name}: no A shot")
            continue
        photos.append(p)
    if not photos:
        raise SystemExit("No usable photos.")

    ratios = tuple(float(x) for x in args.split_ratios.split(","))
    splits, bursts = assign_splits([p.name for p in photos], args.seed, args.split_csv, args.split_by, ratios)
    if args.all_test:
        splits = {n: "test" for n in splits}
    split_dir = lambda s: args.out if args.all_test else args.out / s
    subs = ("input", "mask", "target") + (("background", "pen") if args.mode == "inpaint" else ())
    if args.preview:
        (args.out / "preview").mkdir(parents=True, exist_ok=True)
    for s in (("test",) if args.all_test else ("train", "val", "test")):
        for sub in subs:
            (split_dir(s) / sub).mkdir(parents=True, exist_ok=True)

    rows, rng_train = [], np.random.default_rng(args.seed)
    for p in photos:
        b = cv2.imread(str(p))
        mask = cv2.imread(str(find_file(args.masks, p.stem)), cv2.IMREAD_GRAYSCALE)
        if b is None or mask is None:
            print(f"skip {p.name}: unreadable")
            continue
        if mask.shape != b.shape[:2]:
            mask = cv2.resize(mask, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_NEAREST)
        mask = np.where(mask > 127, 255, 0).astype(np.uint8)
        if cv2.countNonZero(mask) == 0:
            print(f"skip {p.name}: empty mask")
            continue

        aligned, bg_name, radius = "", "", ""
        box = crop_box(mask)
        size = args.size
        if args.mode == "inpaint":
            # work on the crop at 2x the output size: faster, and the fill looks cleaner
            work = 2 * size
            b = crop_resize(b, box, work)
            mask = crop_resize(mask, box, work, nearest=True)
            paper, radius = erase_pen(b, mask, args.shadow_grow, stable_seed(p.stem))
            base = paper.copy()
            base[mask > 0] = b[mask > 0]          # the real pen, without its shadow
            out = lambda im, nearest=False: cv2.resize(
                im, (size, size), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)
        else:
            out = lambda im, nearest=False: crop_resize(im, box, size, nearest)
        if args.mode == "pairs":
            a_path = find_file(args.background_dir, p.stem)
            a, ok = align_to(cv2.imread(str(a_path)), b)
            aligned, bg_name = "yes" if ok else "no", a_path.name
            base = a.copy()
            base[mask > 0] = b[mask > 0]          # paste the real pen onto the pen-free shot
        elif args.mode == "interim":
            base = b.copy()

        split = splits[p.name]
        n_var = args.train_variants if split == "train" else 1
        for v in range(n_var):
            pair_id = f"{p.stem}_v{v}" if split == "train" else p.stem
            rng = rng_train if split == "train" else np.random.default_rng(stable_seed(pair_id))
            params = random_lighting(rng)
            comp = apply_lighting(base, mask, params)
            d = split_dir(split)
            comp_o, mask_o, target_o = out(comp), out(mask, nearest=True), out(b)
            cv2.imwrite(str(d / "input" / f"{pair_id}.png"), comp_o)
            cv2.imwrite(str(d / "mask" / f"{pair_id}.png"), mask_o)
            cv2.imwrite(str(d / "target" / f"{pair_id}.png"), target_o)
            if args.mode == "inpaint":
                cv2.imwrite(str(d / "background" / f"{pair_id}.png"), out(paper))
                cv2.imwrite(str(d / "pen" / f"{pair_id}.png"), np.dstack([comp_o, mask_o]))
            if args.preview and split != "train" and len(list((args.out / "preview").iterdir())) < args.preview:
                cv2.imwrite(str(args.out / "preview" / f"{pair_id}.jpg"), np.hstack([comp_o, target_o]))
            rows.append({
                "pair_id": pair_id, "split": split, "variant": v, "mode": args.mode,
                "source_photo": p.name, "background_photo": bg_name, "burst_id": bursts[p.name],
                "crop_x": box[0], "crop_y": box[1], "crop_side": box[2], "size": args.size,
                **{k: round(val, 4) for k, val in params.items()}, "aligned": aligned,
                "erase_radius": radius,
            })

    with open(args.out / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=META_FIELDS)
        w.writeheader()
        w.writerows(rows)

    originals = {s: len({r["source_photo"] for r in rows if r["split"] == s}) for s in ("train", "val", "test")}
    files = {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")}
    print(f"\noriginal photos per split: {originals}")
    print(f"pairs written per split:   {files}")
    print(f"bursts: {len(set(bursts.values()))}  -> {args.out}")
    if 0 in originals.values() and not args.all_test:
        print("WARNING: a split has no photos. Add photos or pass --split-csv.")


if __name__ == "__main__":
    main()
