"""
pen_demo.py - Try the trained Uformer on ANY pen photo + paper photo.

Steps (the same pipeline the web app will use):
  1. cut the pen out of the pen photo (classical mask, refined by SAM if available;
     a PNG with a transparent background is used as-is)
  2. find the sheet in the paper photo and place the pen on it by simple rules
     (centre of the sheet + your offset, your angle, length = share of the sheet)
  3. naive paste = the pen pixels copied onto the paper (no shadow, its own lighting)
  4. Uformer corrects a 256x256 crop around the pen; the correction is scaled back up and
     added to the full photo, so the photo keeps its full sharpness

In Colab:
    import pen_demo
    demo = pen_demo.Demo(checkpoint, uformer_repo, sam_checkpoint)
    full_naive, full_out, crop_naive, crop_out = demo.run(pen_bgr, paper_bgr, angle=30, size=0.5)

Requires: the files of this project (pen_masks.py, paper_detection.py, train_uformer.py,
build_pairs.py) in the same folder.
"""

import time

import cv2
import numpy as np
import torch

import build_pairs
import paper_detection as paper_det
import pen_masks
from train_uformer import load_for_inference


# --------------------------------------------------------------- pen cut-out ---

PAPER_COLOUR_TOL = 8.0    # colour distance (Lab a, b) still taken as the sheet

def sheet_region(small, shrink=0.03):
    """Inside of the sheet in the (small) pen photo, pulled in from its edges, or None.
    The pen lies on the sheet, while the sheet's own edge (paper against table) is long, thin
    and high-contrast, so without this it can be taken for the pen."""
    h, w = small.shape[:2]
    roi = np.zeros((h, w), np.uint8)
    corners = paper_corners(small)
    if corners is not None:
        cv2.fillPoly(roi, [np.round(corners).astype(np.int32)], 255)
    if corners is None or cv2.countNonZero(roi) > 0.9 * h * w:
        # no sheet outline, or one that is just the photo's frame: grow the sheet from its colour.
        # The paper's colour = the brightest pixels in the middle of the photo (the pen lies on
        # the sheet, so the sheet fills the middle). Shading changes the paper's brightness a lot
        # but its colour hardly at all, while a table differs in colour: so compare colour only
        # (a and b in Lab), and leave out very dark pixels, whose colour is unreliable.
        roi[:] = 0
        lab = cv2.cvtColor(cv2.GaussianBlur(small, (9, 9), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
        mid = lab[h // 4: 3 * h // 4, w // 4: 3 * w // 4].reshape(-1, 3)
        ref = np.median(mid[mid[:, 0] >= np.percentile(mid[:, 0], 60)], axis=0)
        d = np.hypot(lab[..., 1] - ref[1], lab[..., 2] - ref[2])
        th = np.where((d < PAPER_COLOUR_TOL) & (lab[..., 0] > ref[0] - 80), 255, 0).astype(np.uint8)
        th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(th)
        if n < 2:
            return None
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        contours, _ = cv2.findContours(np.where(labels == biggest, 255, 0).astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.fillPoly(roi, [cv2.convexHull(max(contours, key=cv2.contourArea))], 255)
    if not 0.15 * h * w <= cv2.countNonZero(roi) <= 0.95 * h * w:
        return None  # no clear sheet: search the whole photo, as before
    k = max(3, int(shrink * min(h, w)) * 2 + 1)
    return cv2.erode(roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def pen_mask_from_point(img, sam, point):
    """SAM cut-out from one click on the pen (x, y in full-size pixels). 0/255 mask or None."""
    sam.predictor.set_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    masks, scores, _ = sam.predictor.predict(point_coords=np.array([point], np.float32),
                                             point_labels=np.array([1]), multimask_output=True)
    h, w = img.shape[:2]
    best, best_score = None, -1.0
    for m, s in zip(masks, scores):
        m = m.astype(np.uint8) * 255
        c, elongated = pen_masks.pick_pen(m, h * w)
        if c is None:
            continue
        score = s + (0.5 if elongated else 0.0)  # prefer the pen-shaped cut
        if score > best_score:
            best = np.zeros_like(m)
            cv2.drawContours(best, [c], -1, 255, cv2.FILLED)
            best_score = score
    return best


def pen_mask_from_photo(img, sam=None, rgba_alpha=None, point=None):
    """0/255 pen mask at full size, or None. A transparent PNG's alpha wins; then a click on
    the pen (point = (x, y), needs SAM); otherwise the pen is searched for inside the sheet."""
    if rgba_alpha is not None and (rgba_alpha < 128).any():
        return np.where(rgba_alpha > 127, 255, 0).astype(np.uint8)
    if point is not None and sam is not None:
        m = pen_mask_from_point(img, sam, point)
        if m is not None:
            return m
    h, w = img.shape[:2]
    small, scale = pen_masks.downscale(img)
    cand = pen_masks.classical_single(small, "pen_photo")
    sheet = sheet_region(small)
    if sheet is not None:
        cand &= sheet
    contour, _ = pen_masks.pick_pen(cand, small.shape[0] * small.shape[1])
    seed = None
    if contour is not None:
        seed = np.zeros((h, w), np.uint8)
        hull = cv2.convexHull(contour).astype(np.float32) / scale
        cv2.fillPoly(seed, [np.round(hull).astype(np.int32)], 255)
    if sam is not None and seed is not None:
        refined = sam.refine(img, seed=seed)
        if refined is not None and sheet is not None:
            # SAM must not spill over the sheet's edge onto the table
            big_sheet = cv2.resize(cv2.dilate(sheet, np.ones((25, 25), np.uint8)), (w, h),
                                   interpolation=cv2.INTER_NEAREST)
            if cv2.countNonZero(refined & ~big_sheet) > 0.25 * cv2.countNonZero(refined):
                refined = None
        if refined is not None:
            return refined
    return seed


def pen_sprite(img, mask, margin=6):
    """Rotate the pen to lie horizontally and crop it tightly. Returns (sprite, sprite_mask)."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(max(contours, key=cv2.contourArea))
    if rw < rh:
        ang += 90.0
        rw, rh = rh, rw
    rot = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    h, w = mask.shape
    big = int(np.hypot(h, w))
    rot[:, 2] += (big / 2 - cx, big / 2 - cy)  # centre the pen in a big canvas, nothing gets cut
    img_r = cv2.warpAffine(img, rot, (big, big), flags=cv2.INTER_LINEAR)
    mask_r = cv2.warpAffine(mask, rot, (big, big), flags=cv2.INTER_NEAREST)
    x0 = int(max(0, big / 2 - rw / 2 - margin)); x1 = int(min(big, big / 2 + rw / 2 + margin))
    y0 = int(max(0, big / 2 - rh / 2 - margin)); y1 = int(min(big, big / 2 + rh / 2 + margin))
    return img_r[y0:y1, x0:x1], mask_r[y0:y1, x0:x1]


# ------------------------------------------------------------------- paper ---

def paper_corners(img):
    """4 corners of the sheet (full-size pixels), or None -> the whole photo is used."""
    h, w = img.shape[:2]
    scale = paper_det.WORK_SIZE / max(h, w)
    small = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    area = small.shape[0] * small.shape[1]
    corners = paper_det.detect_quad(gray, area)
    if corners is None:
        _, th = cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        corners = paper_det.rect_from_mask(th, gray, area)
    if corners is None:
        return None
    return paper_det.order_corners(corners) / scale


# --------------------------------------------------------------- placement ---

def place(sprite, sprite_mask, paper, corners, angle=0.0, size=0.5, dx=0.0, dy=0.0):
    """Rules-based placement. size = pen length as a share of the sheet's longer side;
    dx, dy = offset from the sheet centre as a share of the sheet's width/height.
    Returns (naive composite, full-size 0/255 mask)."""
    h, w = paper.shape[:2]
    if corners is None:
        corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    centre = corners.mean(axis=0)
    width = (np.linalg.norm(corners[1] - corners[0]) + np.linalg.norm(corners[2] - corners[3])) / 2
    height = (np.linalg.norm(corners[3] - corners[0]) + np.linalg.norm(corners[2] - corners[1])) / 2
    cx, cy = centre[0] + dx * width, centre[1] + dy * height
    scale = size * max(width, height) / sprite.shape[1]
    sh, sw = sprite.shape[:2]
    m = cv2.getRotationMatrix2D((sw / 2, sh / 2), angle, scale)
    m[:, 2] += (cx - sw / 2, cy - sh / 2)
    pen = cv2.warpAffine(sprite, m, (w, h), flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(sprite_mask, m, (w, h), flags=cv2.INTER_LINEAR)
    mask = np.where(mask > 127, 255, 0).astype(np.uint8)
    comp = paper.copy()
    comp[mask > 0] = pen[mask > 0]
    return comp, mask


# ------------------------------------------------------------------- model ---

class Demo:
    def __init__(self, checkpoint, uformer_repo, sam_checkpoint=None, size=256):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_for_inference(checkpoint, uformer_repo, self.device)
        self.size = size
        self.sam = None
        if sam_checkpoint:
            try:
                self.sam = pen_masks.SamRefiner(sam_checkpoint, "vit_b")
            except Exception as e:  # SAM is optional
                print("SAM not used:", e)
        # warm-up: the first GPU call is slow, so it would make the first reported time look wrong
        with torch.no_grad():
            x = torch.zeros(1, 3, size, size, device=self.device)
            self.model(x, torch.zeros(1, 1, size, size, device=self.device))
        self.last_model_seconds = 0.0

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    @torch.no_grad()
    def correct(self, comp, mask):
        """Uformer on the 256 crop around the pen. Returns (full output, crop naive, crop output, box)."""
        box = build_pairs.crop_box(mask)
        c = build_pairs.crop_resize(comp, box, self.size)
        m = build_pairs.crop_resize(mask, box, self.size, nearest=True)
        t = lambda x: torch.from_numpy(x.transpose(2, 0, 1).astype(np.float32) / 255.0)[None].to(self.device)
        inp = t(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
        msk = (t(m[..., None]) > 0.5).float()
        self._sync()
        t0 = time.perf_counter()
        pred = self.model(inp, msk).clamp(0, 1)
        self._sync()
        self.last_model_seconds = time.perf_counter() - t0  # the Uformer itself, on the 256 x 256 crop
        pred = pred[0].permute(1, 2, 0).cpu().numpy()
        out_crop = cv2.cvtColor((pred * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
        # add the (smooth) correction back to the full-resolution photo -> stays sharp
        x, y, s = box
        delta = out_crop.astype(np.float32) - c.astype(np.float32)
        delta = cv2.resize(delta, (s, s), interpolation=cv2.INTER_CUBIC)
        # fade the correction out over the outer 12% of the crop: no visible square seam
        ramp = np.minimum(np.arange(s), np.arange(s)[::-1]) / max(1.0, 0.12 * s)
        fade = np.clip(np.minimum.outer(ramp, ramp), 0, 1).astype(np.float32)
        delta *= fade[..., None]
        full = comp.astype(np.float32)
        full[y:y + s, x:x + s] += delta
        return np.clip(full + 0.5, 0, 255).astype(np.uint8), c, out_crop, box

    def run(self, pen_img, paper_img, angle=0.0, size=0.5, dx=0.0, dy=0.0, pen_alpha=None, pen_point=None):
        """pen_img / paper_img: BGR uint8. pen_point = (x, y) of a click on the pen, optional.
        Returns dict of BGR images + notes + timings (seconds)."""
        t_start = time.perf_counter()
        mask = pen_mask_from_photo(pen_img, self.sam, pen_alpha, pen_point)
        if mask is None:
            raise ValueError("No pen found in the pen photo. Click on the pen in the green-outline "
                             "picture and run again, or use a PNG with the background removed.")
        sprite, sprite_mask = pen_sprite(pen_img, mask)
        corners = paper_corners(paper_img)
        comp, full_mask = place(sprite, sprite_mask, paper_img, corners, angle, size, dx, dy)
        if cv2.countNonZero(full_mask) == 0:
            raise ValueError("The pen landed outside the photo. Reduce the offset or size.")
        full_out, crop_naive, crop_out, box = self.correct(comp, full_mask)
        overlay = pen_img.copy()
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, cnts, -1, (0, 255, 0), max(2, pen_img.shape[1] // 300))
        if pen_point is not None:
            r = max(6, pen_img.shape[1] // 120)
            c = (int(pen_point[0]), int(pen_point[1]))
            cv2.circle(overlay, c, r, (255, 255, 255), -1)
            cv2.circle(overlay, c, r - 2, (0, 200, 0), -1)
        if corners is not None:
            cv2.polylines(comp_view := comp.copy(), [corners.astype(np.int32)], True, (255, 0, 0),
                          max(2, comp.shape[1] // 300))
        else:
            comp_view = comp.copy()
        x, y, s = box
        cv2.rectangle(comp_view, (x, y), (x + s, y + s), (0, 200, 255), max(2, comp.shape[1] // 300))
        return {"pen_mask": overlay, "placement": comp_view, "naive": comp, "uformer": full_out,
                "crop_naive": crop_naive, "crop_uformer": crop_out,
                "paper_found": corners is not None,
                "model_seconds": self.last_model_seconds,                 # Uformer only
                "total_seconds": time.perf_counter() - t_start}           # cut-out + placement + Uformer
