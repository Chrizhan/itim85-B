"""
train_uformer.py - Transformer model (Uformer) for pen-on-paper composite refinement.

Task (shared with the GAN and Diffusion models):
  input  = naive composite (RGB) + pen mask  -> 4 channels, 256x256
  output = realistic image (RGB), 256x256
  data   = PAIRS_READY/{train,val,test}/{input,mask,target}  (made by build_pairs.py)

Model: official Uformer (https://github.com/ZhendongWang6/Uformer, MIT license) with dd_in=4.
With dd_in=4 Uformer returns only a correction, so this wrapper adds it to the composite:
    output = composite + Uformer([composite, mask])
Values are in [0, 1] inside this model (normalization may differ per model; document it).

Commands:
  python train_uformer.py train --data PAIRS_READY --out runs/uformer --uformer-repo Uformer
  python train_uformer.py eval  --data PAIRS_READY --out runs/uformer --uformer-repo Uformer --split test

Training resumes automatically from <out>/last.pth (Colab disconnects). Re-run the SAME
command when resuming: changing --epochs breaks the learning-rate schedule. To train longer,
start a new --out folder.
Outputs in <out>: last.pth, best.pth, train_log.csv, config.json,
                  eval_<split>/ (images, per_image.csv, summary.json)

Requires: torch, timm, einops, opencv-python, numpy, scikit-image
"""

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ARCHS = {
    # name: Uformer kwargs (from Uformer/utils/model_utils.py)
    "Uformer_T": dict(embed_dim=16),
    "Uformer_S": dict(embed_dim=32),
    "Uformer_B": dict(embed_dim=32, depths=[1, 2, 8, 8, 2, 8, 8, 2, 1]),
}


# -------------------------------------------------------------------- data ---

class PairDataset(Dataset):
    def __init__(self, root, split, augment=False):
        self.dir = Path(root) / split
        self.ids = sorted(p.stem for p in (self.dir / "input").glob("*.png"))
        if not self.ids:
            raise FileNotFoundError(f"No pairs in {self.dir / 'input'}")
        self.augment = augment

    def __len__(self):
        return len(self.ids)

    def _read(self, sub, pid, gray=False):
        flag = cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR
        img = cv2.imread(str(self.dir / sub / f"{pid}.png"), flag)
        if img is None:
            raise FileNotFoundError(self.dir / sub / f"{pid}.png")
        return img if gray else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def __getitem__(self, i):
        pid = self.ids[i]
        inp, tgt = self._read("input", pid), self._read("target", pid)
        mask = self._read("mask", pid, gray=True)[..., None]
        if self.augment:  # same flip/rotation for all three images
            k = np.random.randint(4)
            flip = np.random.rand() < 0.5
            aug = lambda x: np.ascontiguousarray(np.rot90(x[:, ::-1] if flip else x, k))
            inp, tgt, mask = aug(inp), aug(tgt), aug(mask)
        t = lambda x: torch.from_numpy(x.transpose(2, 0, 1).astype(np.float32) / 255.0)
        return {"input": t(inp), "mask": (t(mask) > 0.5).float(), "target": t(tgt), "id": pid}


# ------------------------------------------------------------------- model ---

class PenUformer(nn.Module):
    def __init__(self, uformer_repo, arch, img_size):
        super().__init__()
        sys.path.insert(0, str(Path(uformer_repo).resolve()))
        from model import Uformer  # official implementation
        self.net = Uformer(img_size=img_size, in_chans=3, dd_in=4, win_size=8, token_projection="linear",
                           token_mlp="leff", modulator=True, **ARCHS[arch])

    def forward(self, comp, mask):
        return comp + self.net(torch.cat([comp, mask], dim=1))


def load_pretrained(model, path):
    """Load official Uformer weights; layers whose shape changed (the 4-channel input) are skipped."""
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # Official Uformer checkpoints also store optimizer objects. Only do this for the
        # file downloaded from the official Uformer README.
        print("note: checkpoint has non-tensor objects; loading with weights_only=False")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    state = {k.replace("module.", "", 1): v for k, v in state.items()}
    own = model.net.state_dict()
    keep = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    model.net.load_state_dict(keep, strict=False)
    skipped = sorted(set(own) - set(keep))
    print(f"pretrained: loaded {len(keep)}/{len(own)} tensors; re-initialised: {skipped[:6]}{' ...' if len(skipped) > 6 else ''}")


# ----------------------------------------------------------------- metrics ---

def near_pen(mask, px=15):
    """Pen mask grown by px pixels: the region where shadow and edges are judged."""
    return F.max_pool2d(mask, kernel_size=2 * px + 1, stride=1, padding=px)


def psnr(a, b, region=None):
    se = (a - b) ** 2
    if region is not None:
        r = region.expand_as(se)
        mse = (se * r).sum(dim=(1, 2, 3)) / r.sum(dim=(1, 2, 3)).clamp(min=1)
    else:
        mse = se.mean(dim=(1, 2, 3))
    return 10 * torch.log10(1.0 / mse.clamp(min=1e-10))


def ssim_np(a, b):
    from skimage.metrics import structural_similarity
    return structural_similarity(a, b, channel_axis=2, data_range=1.0)


def weighted_l1(out, tgt, mask, near_weight):
    """Charbonnier loss; pixels near the pen count (1 + near_weight) times."""
    w = 1.0 + near_weight * near_pen(mask)
    return (torch.sqrt((out - tgt) ** 2 + 1e-6) * w).sum() / (w.sum() * 3)


# ------------------------------------------------------------------- train ---

def make_model(args, device):
    model = PenUformer(args.uformer_repo, args.arch, args.size).to(device)
    return model


def evaluate_loader(model, loader, device, amp):
    model.eval()
    p_full, p_near, b_full, b_near = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            inp, mask, tgt = (batch[k].to(device) for k in ("input", "mask", "target"))
            with torch.autocast(device_type=device.type, enabled=amp):
                out = model(inp, mask)
            out = out.float().clamp(0, 1)
            region = near_pen(mask)
            p_full += psnr(out, tgt).tolist()
            p_near += psnr(out, tgt, region).tolist()
            b_full += psnr(inp, tgt).tolist()
            b_near += psnr(inp, tgt, region).tolist()
    # plain floats, so checkpoints load with torch.load(weights_only=True)
    return {"psnr": float(np.mean(p_full)), "psnr_near_pen": float(np.mean(p_near)),
            "naive_psnr": float(np.mean(b_full)), "naive_psnr_near_pen": float(np.mean(b_near))}


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = args.amp and device.type == "cuda"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_ds = PairDataset(args.data, "train", augment=True)
    val_ds = PairDataset(args.data, "val")
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=len(train_ds) > args.batch)
    val_dl = DataLoader(val_ds, batch_size=args.batch, num_workers=args.workers)

    model = make_model(args, device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)
    steps = args.epochs * max(1, len(train_dl))
    warm = min(500, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    start, best = 0, -1.0
    if (out / "last.pth").exists():
        ck = torch.load(out / "last.pth", map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start, best = ck["epoch"] + 1, ck["best"]
        print(f"resumed from epoch {start}, best near-pen PSNR {best:.2f}")
    elif args.pretrained:
        load_pretrained(model, args.pretrained)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    cfg = {**vars(args), "trainable_params": n_params, "device": str(device),
           "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
           "train_pairs": len(train_ds), "val_pairs": len(val_ds)}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"{args.arch}: {n_params / 1e6:.2f} M params | train {len(train_ds)} | val {len(val_ds)} | {cfg['gpu']}")

    log_path = out / "train_log.csv"
    new_log = not log_path.exists()
    t_start = time.time()
    for epoch in range(start, args.epochs):
        model.train()
        losses = []
        for batch in train_dl:
            inp, mask, tgt = (batch[k].to(device) for k in ("input", "mask", "target"))
            with torch.autocast(device_type=device.type, enabled=amp):
                pred = model(inp, mask)
            loss = weighted_l1(pred.float(), tgt, mask, args.near_weight)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())

        m = evaluate_loader(model, val_dl, device, amp)
        is_best = m["psnr_near_pen"] > best
        best = max(best, m["psnr_near_pen"])
        row = {"epoch": epoch, "loss": round(float(np.mean(losses)), 5), "lr": opt.param_groups[0]["lr"],
               **{k: round(float(v), 3) for k, v in m.items()},
               "hours": round((time.time() - t_start) / 3600, 3),
               "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else 0}
        with open(log_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new_log:
                w.writeheader(); new_log = False
            w.writerow(row)
        print(f"epoch {epoch:4d} loss {row['loss']:.4f} | val PSNR {m['psnr']:.2f} (naive {m['naive_psnr']:.2f}) "
              f"| near-pen {m['psnr_near_pen']:.2f} (naive {m['naive_psnr_near_pen']:.2f}){'  *best*' if is_best else ''}")

        if is_best:
            torch.save({"model": model.state_dict(), "arch": args.arch, "size": args.size, "epoch": epoch,
                        "val": m}, out / "best.pth")
        if epoch % args.save_every == 0 or epoch == args.epochs - 1:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": epoch, "best": best}, out / "last.pth")


# -------------------------------------------------------------------- eval ---

def load_for_inference(ckpt_path, uformer_repo, device):
    ck = torch.load(ckpt_path, map_location=device)
    model = PenUformer(uformer_repo, ck["arch"], ck["size"]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval()


def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    ckpt = out / "best.pth"
    model = load_for_inference(ckpt, args.uformer_repo, device)
    ds = PairDataset(args.data, args.split)
    save_dir = out / f"eval_{args.split}"
    (save_dir / "images").mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    rows, times = [], []
    with torch.no_grad():
        for i in range(len(ds)):
            s = ds[i]
            inp, mask, tgt = (s[k][None].to(device) for k in ("input", "mask", "target"))
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred = model(inp, mask).clamp(0, 1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            region = near_pen(mask)
            o = pred[0].permute(1, 2, 0).cpu().numpy()
            g = tgt[0].permute(1, 2, 0).cpu().numpy()
            n = inp[0].permute(1, 2, 0).cpu().numpy()
            rows.append({
                "id": s["id"],
                "psnr": psnr(pred, tgt).item(), "psnr_near_pen": psnr(pred, tgt, region).item(), "ssim": ssim_np(o, g),
                "naive_psnr": psnr(inp, tgt).item(), "naive_psnr_near_pen": psnr(inp, tgt, region).item(),
                "naive_ssim": ssim_np(n, g), "seconds": times[-1],
            })
            cv2.imwrite(str(save_dir / "images" / f"{s['id']}.png"),
                        cv2.cvtColor((o * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))

    with open(save_dir / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    mean = lambda k: float(np.mean([r[k] for r in rows]))
    summary = {
        "split": args.split, "images": len(rows), "checkpoint": str(ckpt),
        **{k: round(mean(k), 4) for k in ("psnr", "psnr_near_pen", "ssim", "naive_psnr", "naive_psnr_near_pen", "naive_ssim")},
        "sec_per_image_median": round(float(np.median(times[1:] or times)), 4),  # first call includes warm-up
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else None,
        "trainable_params": sum(p.numel() for p in model.parameters()),
        "checkpoint_mb": round(ckpt.stat().st_size / 1e6, 1),
    }
    (save_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["train", "eval"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--uformer-repo", default="Uformer")
    ap.add_argument("--arch", default="Uformer_B", choices=list(ARCHS))
    ap.add_argument("--pretrained", help="official Uformer_B checkpoint (e.g. SIDD or GoPro model_best.pth)")
    ap.add_argument("--size", type=int, default=256, help="must be a multiple of 128")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--near-weight", type=float, default=4.0, help="extra loss weight around the pen")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--save-every", type=int, default=1)
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    if args.size % 128:
        ap.error("--size must be a multiple of 128 (Uformer: 4 downsamplings x window 8)")
    train(args) if args.command == "train" else evaluate(args)


if __name__ == "__main__":
    main()
