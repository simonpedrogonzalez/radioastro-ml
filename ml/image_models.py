"""Image models on v220: CNN and DINOv2 against the PICK4 families (docs/image_model_comparison_v220.md).

  python -m ml.image_models cache  --output ml/runs/image-models-v220 --jobs 32   # CPU: product check + input cache
  python -m ml.image_models smoke  --output ... --model resnet_all                 # GPU: 1 seed, 2 epochs, 5 templates
  python -m ml.image_models fit    --output ... --model resnet_all --seed 45 [--channels parity]
  python -m ml.image_models report --output ...                                    # Table 2 rows, supplement, report

Same rows, targets, scales, loss J and scores as ml.paper_final (train -> validation); validation is never used for
early stopping or the learning-rate choice (inner 15% template hold-out of the training split, seed 45).
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from ml import image_feature_experiment as ife
from ml import multitask as mt
from ml.fft_ablation_report import row_J
from scripts.preprocessing.schema import atomic_write_json

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "runs/dataset-v2-220-{split}/manifest.json"
PAPER = "ml/runs/paper-final-v220-templatefolds"   # template-grouped refit (docs/paper_final_template_folds.md)
SPLITS = ("train", "val")
SEEDS = (45, 46, 47)
CHANNELS = ("D", "PSF", "M", "C", "R", "I", "E_R", "O_R", "E_D", "O_D")
CHANNEL_SETS = dict(all=CHANNELS, products=("D", "PSF", "M", "C", "R", "I"), parity=("E_R", "O_R", "E_D", "O_D"),
                    residual=("R",))
MODELS = ("resnet_all", "resnet_head", "dino_linear", "dino_last")
SIZE = 224
INNER_FRACTION, INNER_SEED = .15, 45
LR_SCALES = (1., 3., 10.)
MAX_EPOCHS, PATIENCE, BATCH = 30, 5, 64
BOOTS, BOOT_SEED = 10000, 20261214   # the draws of paper-final-v220/validation/table2.json


def resolve(p):
    return ife._resolve(p)


def load_split(split):
    from ml.paper_final import model as md
    return md.load_split(MANIFEST.format(split=split), split)


# ---------------------------------------------------------------- input cache (CPU)

def _case_inputs(job):
    """(10, 224, 224) float16 inputs of one case and the image-scale check value."""
    import torch
    from astropy.io import fits
    from torch.nn import functional as F

    from ml.nn_common import parity_channels
    from scripts.clean_recovery_noise_sweep import convolve_model
    i, folder, cid, sigma = job
    rec = json.loads((folder / "cases" / cid / "record.json").read_text())
    products = rec.get("products") or {}
    lost = [k for k in ("dirty", "psf", "model", "residual", "clean", "support")
            if k not in products or not (folder / products[k]).exists()]
    if lost:
        return i, None, lost
    planes = {}
    for key in ("dirty", "psf", "model", "residual", "clean"):
        with fits.open(folder / products[key]) as h:
            planes[key] = np.squeeze(np.asarray(h[0].data, np.float64))
            if key == "clean":
                header = h[0].header.copy()
        if planes[key].shape != (256, 256) or not np.isfinite(planes[key]).all():
            raise ValueError(f"{folder}: {key} is not a finite 256x256 plane")
    with np.load(folder / products["support"]) as z:
        omega = z["valid"]
    D, R, I, M = planes["dirty"], planes["residual"], planes["clean"], planes["model"]
    s = max(float(np.abs(I[omega]).max()), sigma)    # image scale s = max(max_Omega |I|, sigma_NA)
    C = convolve_model(M, header)
    pR = parity_channels(torch.from_numpy(R)).numpy()
    pD = parity_channels(torch.from_numpy(D)).numpy()
    noise = lambda x: np.arcsinh(x / sigma)
    stack = np.stack([noise(D), planes["psf"], np.arcsinh(M / s), noise(C), noise(R), noise(I),
                      noise(pR[0]), noise(pR[1]), noise(pD[0]), noise(pD[1])]).astype(np.float32)
    out = F.interpolate(torch.from_numpy(stack)[None], (SIZE, SIZE), mode="bilinear", align_corners=False,
                        antialias=True)[0].numpy().astype(np.float16)
    return i, out, s


def file_sha(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def stage_cache(a):
    from multiprocessing import Pool
    out = resolve(a.output) / "cache"
    out.mkdir(parents=True, exist_ok=True)
    meta, missing = {}, []
    for split in SPLITS:
        data = load_split(split)
        names = list(map(str, data["feature_names"]))
        runs = {e["tag"]: resolve(e["run"]) for e in json.loads(resolve(MANIFEST.format(split=split)).read_text())["parts"]}
        sigma = data["X"][:, names.index("sigma_NA")].astype(float)
        jobs = []
        for i, case in enumerate(map(str, data["case_ids"])):
            tag, cid = case.split("/", 1)
            jobs.append((i, runs[tag], cid, float(sigma[i])))
        meta[split] = dict(data=data, jobs=jobs, sigma=sigma)
        print(f"{split}: {len(jobs)} cases", flush=True)
    info = dict(channels=list(CHANNELS), size=SIZE, dtype="float16", splits={})
    for split in SPLITS:
        m = meta[split]
        n = len(m["jobs"])
        arr = np.lib.format.open_memmap(out / f"{split}.npy.tmp", mode="w+", dtype=np.float16,
                                        shape=(n, len(CHANNELS), SIZE, SIZE))
        s_check = np.empty(n)
        t0 = time.time()
        with Pool(a.jobs) as pool:
            for k, (i, x, sc) in enumerate(pool.imap_unordered(_case_inputs, m["jobs"], chunksize=8), 1):
                if x is None:      # sc lists the missing products
                    missing.append(dict(split=split, row=str(m["data"]["row_ids"][i]),
                                        case=str(m["data"]["case_ids"][i]), missing=sc))
                    continue
                arr[i] = x
                s_check[i] = sc
                if k % 1000 == 0 or k == n:
                    print(f"{split}: {k}/{n} ({time.time() - t0:.0f} s)", flush=True)
        arr.flush()
        del arr
        atomic_write_json(out / "missing_products.json", missing)
        if missing:
            raise SystemExit(f"{len(missing)} cases miss products (see {out / 'missing_products.json'}); not re-imaging")
        os.replace(out / f"{split}.npy.tmp", out / f"{split}.npy")
        d = m["data"]
        with open(out / f"{split}_meta.tmp.npz", "wb") as fh:
            np.savez_compressed(fh, row_ids=np.asarray(d["row_ids"]).astype(str),
                                case_ids=np.asarray(d["case_ids"]).astype(str),
                                source_ids=np.asarray(d["source_ids"]).astype(str), sigma_NA=m["sigma"], s=s_check)
        os.replace(out / f"{split}_meta.tmp.npz", out / f"{split}_meta.npz")
        info["splits"][split] = dict(rows=n, seconds=time.time() - t0, sha256=file_sha(out / f"{split}.npy"),
                                     s_over_sigma_NA=[float(v) for v in np.percentile(s_check / m["sigma"], [0, 50, 100])])
        print(split, info["splits"][split], flush=True)
    # Per-channel standardization statistics from the training rows only.
    x = np.load(out / "train.npy", mmap_mode="r")
    acc = np.zeros((len(CHANNELS), 2))
    for start in range(0, len(x), 500):
        b = np.asarray(x[start:start + 500], np.float64)
        acc[:, 0] += b.sum((0, 2, 3)); acc[:, 1] += np.square(b).sum((0, 2, 3))
    count = len(x) * SIZE * SIZE
    mean = acc[:, 0] / count
    std = np.sqrt(np.maximum(acc[:, 1] / count - mean ** 2, 0))
    info["statistics"] = {c: dict(mean=float(mu), std=float(sd)) for c, mu, sd in zip(CHANNELS, mean, std)}
    info["scaling"] = ("D, C, R, I, E_R, O_R, E_D, O_D: asinh(x / sigma_NA); M (Jy/pixel): asinh(M / s) with "
                       "s = max(max_Omega |I|, sigma_NA) from the pixels; PSF: as is "
                       "(peak one); E, O from the native 256x256 R and D about pixel (128, 128) "
                       "(ml.nn_common.parity_channels); C = M * B with the clean-image header (convolve_model); then "
                       "bilinear antialiased resize to 224x224, float16; per-channel standardization with the "
                       "training-row statistics at fit time")
    info["hash"] = hashlib.sha256((info["splits"]["train"]["sha256"] + info["splits"]["val"]["sha256"]).encode()).hexdigest()
    atomic_write_json(out / "cache.json", info)
    print("CACHE", info["hash"], flush=True)


# ---------------------------------------------------------------- models (GPU)

class Net:
    """Backbone (pooled embedding) + [log10 s, log10 sigma_NA] -> Linear(e+2, 64) -> ReLU -> Linear(64, 11)."""

    @staticmethod
    def build(kind):
        import torch
        from torch import nn
        from torchvision.models import ResNet18_Weights, resnet18

        from ml import dinov2, resnet18 as rn

        if kind.startswith("resnet"):
            mode = kind.split("_")[1]
            backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            rn._replace_input(backbone, len(CHANNELS))
            emb = backbone.fc.in_features
            backbone.fc = nn.Identity()
            adapter = nn.Identity()
            backbone.requires_grad_(mode == "all")
            last = None
        else:
            mode = kind.split("_")[1]
            local = Path(os.environ.get("TORCH_HOME", "")) / "hub" / f"facebookresearch_dinov2_{dinov2.HUB_REVISION}"
            backbone = (torch.hub.load(str(local), "dinov2_vits14", source="local") if local.is_dir()
                        else torch.hub.load(dinov2.HUB_REPOSITORY, "dinov2_vits14", trust_repo=True))
            emb = 384
            adapter = nn.Conv2d(len(CHANNELS), 3, 1)
            backbone.requires_grad_(False)
            last = backbone.blocks[-1] if mode == "last" else None
            if last is not None:
                last.requires_grad_(True)
        head = nn.Sequential(nn.Linear(emb + 2, 64), nn.ReLU(), nn.Linear(64, 11))

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.adapter, self.backbone, self.head = adapter, backbone, head

            def forward(self, x, z):
                return self.head(torch.cat([self.backbone(self.adapter(x)).float(), z], 1))

        model = Model()

        def set_train_mode():
            if kind == "resnet_head":
                model.backbone.eval()
            elif kind.startswith("dino"):
                model.backbone.eval()
                if last is not None:
                    last.train()

        # Base learning rates of ml/resnet18.py and ml/dinov2.py (head 1e-3, fine-tuned backbone parts 1e-5).
        groups = [(list(head.parameters()) + list(adapter.parameters()), 1e-3)]
        if kind == "resnet_all":
            groups.append((list(backbone.parameters()), 1e-5))
        if last is not None:
            groups.append((list(last.parameters()), 1e-5))
        return model, groups, set_train_mode


def torch_J(raw, t, w):
    """Batch mean of J (ml.multitask.fit_mlp's loss; row_J for the 11-output task)."""
    import torch.nn.functional as F
    return ((w * (raw[:, :3] - t[:, :3]).square()).mean() + (raw[:, 3] - t[:, 3]).square().mean()
            + F.binary_cross_entropy_with_logits(raw[:, 4:7], t[:, 4:7]) + (raw[:, 7:10] - t[:, 7:10]).square().mean()
            + (raw[:, 10] - t[:, 10]).square().mean())


class Data:
    """Cached inputs in host memory (float16), standardized and channel-masked on the GPU."""

    def __init__(self, out, split, channels, rows=None):
        import torch
        cache = resolve(out) / "cache"
        info = json.loads((cache / "cache.json").read_text())
        x = np.load(cache / f"{split}.npy", mmap_mode="r")
        t0 = time.time()
        self.x = torch.from_numpy(np.array(x if rows is None else x[np.sort(rows)]))   # copy into host memory
        print(f"loaded {split} inputs {tuple(self.x.shape)} in {time.time() - t0:.0f} s", flush=True)
        with np.load(cache / f"{split}_meta.npz") as z:
            self.meta = {k: z[k] for k in z.files}
        if rows is not None:
            self.meta = {k: v[np.sort(rows)] for k, v in self.meta.items()}
        st = info["statistics"]
        self.mean = torch.tensor([st[c]["mean"] for c in CHANNELS])[None, :, None, None]
        self.std = torch.tensor([st[c]["std"] for c in CHANNELS])[None, :, None, None]
        self.keep = torch.tensor([float(c in CHANNEL_SETS[channels]) for c in CHANNELS])[None, :, None, None]
        self.z = np.column_stack([np.log10(self.meta["s"]), np.log10(self.meta["sigma_NA"])]).astype(np.float32)
        self.info = info

    def to(self, device):
        self.mean, self.std, self.keep = (v.to(device) for v in (self.mean, self.std, self.keep))
        return self

    def batch(self, idx, device, zstat, rotate=False):
        import torch
        x = self.x[idx].to(device, non_blocking=True).float()
        x = (x - self.mean) / self.std * self.keep
        if rotate:   # one random right-angle rotation per case, all channels together (no flips, as v1)
            k = torch.randint(4, (len(idx),))
            for r in range(1, 4):
                sel = (k == r).nonzero().flatten().to(device)
                if len(sel):
                    x[sel] = torch.rot90(x[sel], r, (-2, -1))
        z = torch.from_numpy((self.z[idx] - zstat[0]) / zstat[1]).to(device)
        return x.contiguous(memory_format=torch.channels_last), z


def subset(data, idx):
    n = len(data["X"])
    return {k: (v[idx] if getattr(v, "shape", ())[:1] == (n,) else v) for k, v in data.items()}


def inner_split(train):
    from sklearn.model_selection import GroupShuffleSplit

    g = np.asarray(train["source_ids"]).astype(str)     # grouped by template (source ID)
    fit, hold = next(GroupShuffleSplit(1, test_size=INNER_FRACTION, random_state=INNER_SEED).split(train["X"], groups=g))
    if set(g[fit]) & set(g[hold]):
        raise ValueError("inner hold-out group leakage")
    return np.sort(fit), np.sort(hold), g


@np.errstate(all="ignore")
def predict(model, data, rows, device, zstat, amp):
    import torch
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=amp, enabled=device.type == "cuda"):
        for start in range(0, len(rows), 256):
            x, z = data.batch(rows[start:start + 256], device, zstat)
            out.append(model(x, z).float().cpu().numpy())
    return np.concatenate(out).astype(float)


def train_one(kind, channels, seed, lr_scale, data, truth, fit_rows, hold_rows, scale, device, epochs, patience, log):
    import torch
    torch.manual_seed(seed); np.random.seed(seed)
    model, groups_, set_train_mode = Net.build(kind)
    model = model.to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW([dict(params=p, lr=lr * lr_scale) for p, lr in groups_], weight_decay=1e-4)
    amp = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler(enabled=amp == torch.float16 and device.type == "cuda")
    tgt = torch.tensor(mt.targets(truth, scale), dtype=torch.float32)
    w = torch.tensor(truth["o"] / truth["pi"], dtype=torch.float32)
    zstat = (data.z[fit_rows].mean(0), data.z[fit_rows].std(0))
    hold = subset(truth, hold_rows)
    rng = np.random.default_rng(seed)
    hist, best, best_state, best_epoch, stale = [], np.inf, None, 0, 0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train(); set_train_mode()
        loss_sum, nb = 0., 0
        for idx in np.array_split(rng.permutation(fit_rows), max(1, math.ceil(len(fit_rows) / BATCH))):
            x, z = data.batch(idx, device, zstat, rotate=True)
            with torch.autocast("cuda", dtype=amp, enabled=device.type == "cuda"):
                raw = model(x, z)
            loss = torch_J(raw.float(), tgt[idx].to(device), w[idx].to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            loss_sum += float(loss.detach()); nb += 1
        t_train = time.time() - t0
        raw_h = predict(model, data, hold_rows, device, zstat, amp)
        J = float(row_J(raw_h, hold, scale).mean())
        hist.append(dict(epoch=epoch, train_J=loss_sum / nb, inner_J=J, train_seconds=t_train,
                         eval_seconds=time.time() - t0 - t_train,
                         peak_gpu_gb=torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0))
        log(f"{kind}/{channels}/seed{seed}/lr x{lr_scale:g}: epoch {epoch} train J {hist[-1]['train_J']:.4f} "
            f"inner J {J:.4f} ({t_train:.0f}+{hist[-1]['eval_seconds']:.0f} s)")
        if not np.isfinite(J):
            break
        if J < best - 1e-6:
            best, best_epoch, stale = J, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, dict(lr_scale=lr_scale, best_epoch=best_epoch, inner_J=best, history=hist), zstat, amp, best_state


def stage_fit(a, smoke=False):
    import torch
    from ml.paper_final import model as md
    out = resolve(a.output)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    train, val = load_split("train"), load_split("val")
    fit_rows, hold_rows, g = inner_split(train)
    lr_scales = [float(v) for v in a.lr_scales.split(",")]
    epochs, patience = a.max_epochs, a.patience
    if smoke:   # 5 training templates (groups) of the inner fitting rows, 2 epochs, one learning rate
        chosen = sorted(set(g[fit_rows]))[:5]
        fit_rows = fit_rows[np.isin(g[fit_rows], chosen)]
        lr_scales, epochs = lr_scales[:1], 2
    folder = out / ("smoke" if smoke else "fits") / f"{a.model}__{a.channels}" / f"seed{a.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if not smoke and (folder / "predictions.npz").exists():
        print("DONE already", folder); return
    lines = []

    def log(msg):
        print(msg, flush=True); lines.append(msg)
    tdata = Data(out, "train", a.channels).to(device)
    if list(map(str, tdata.meta["row_ids"])) != list(map(str, train["row_ids"])):
        raise SystemExit("cache train rows differ from load_split")
    scale = mt.scales(train)      # target scales from all training rows, as Table 2
    t0 = time.time()
    trials, best = [], None
    for lr in lr_scales:
        model, rec, zstat, amp, state = train_one(a.model, a.channels, a.seed, lr, tdata, train, fit_rows, hold_rows,
                                                  scale, device, epochs, patience, log)
        trials.append(rec)
        if best is None or rec["inner_J"] < best[1]["inner_J"]:
            best = (model, rec, zstat, amp, state)
        else:
            del model
        torch.cuda.empty_cache()
    model, rec, zstat, amp, state = best
    vdata = Data(out, "val", a.channels).to(device)
    if list(map(str, vdata.meta["row_ids"])) != list(map(str, val["row_ids"])):
        raise SystemExit("cache validation rows differ from load_split")
    raw = predict(model, vdata, np.arange(len(val["X"])), device, zstat, amp)
    settings = dict(model=a.model, channels=a.channels, channel_list=list(CHANNEL_SETS[a.channels]), seed=a.seed,
                    lr_scales=lr_scales, chosen_lr_scale=rec["lr_scale"], best_epoch=rec["best_epoch"],
                    inner_J=rec["inner_J"], max_epochs=epochs, patience=patience, batch=BATCH,
                    optimizer="AdamW weight decay 1e-4; base lr head/adapter 1e-3, fine-tuned backbone 1e-5",
                    amp=str(amp), inner=dict(fraction=INNER_FRACTION, seed=INNER_SEED, fit_rows=len(fit_rows),
                                             hold_rows=len(hold_rows), fit_groups=len(set(g[fit_rows]))),
                    scalar_inputs=dict(names=["log10 s", "log10 sigma_NA"], mean=zstat[0].tolist(), std=zstat[1].tolist()),
                    cache_hash=tdata.info["hash"], channel_statistics=tdata.info["statistics"], scale=scale.tolist(),
                    seconds=time.time() - t0, device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
                    trials=trials)
    md.save_prediction(folder / "predictions.npz", val["row_ids"], raw, mt.decode(raw, scale),
                       **{k: v for k, v in settings.items() if k not in ("trials", "channel_statistics")})
    if not smoke:
        torch.save(dict(state=state, settings=settings), folder / "checkpoint.pt")
    atomic_write_json(folder / "settings.json", settings)
    (folder / "log.txt").write_text("\n".join(lines) + "\n")
    print("FIT", folder, "seconds", round(settings["seconds"]), "val eC RMSE",
          float(np.sqrt(np.mean((mt.decode(raw, scale)[:, 3] - val["eC"]) ** 2))), flush=True)


# ---------------------------------------------------------------- scores and report

def label(model, channels):
    names = dict(resnet_all="ResNet-18 all", resnet_head="ResNet-18 head", dino_linear="DINOv2-S/14 linear",
                 dino_last="DINOv2-S/14 last")
    return names[model] + ("" if channels == "all" else f" ({channels} channels)")


def stage_report(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ml.paper_final import model as md
    from ml.paper_final import report as rp
    from ml.paper_final import scores as sc
    out = resolve(a.output)
    paper = resolve(PAPER) / "validation"
    train, val = load_split("train"), load_split("val")
    truth = {k: val[k] for k in ("eC", "y_all", "b", "o", "pi", "d", "p", "eD", "mask", "source_ids", "X", "row_ids")}
    fams = json.loads((paper / "settings.json").read_text())
    models, labels, settings = {}, {}, {}
    ref = {"xgb_mlp": [(r, d, np.asarray(fams["xgb_mlp"]["scale"]))
                       for r, d in md.load_predictions(paper, fams["xgb_mlp"]["files"], val["row_ids"])]}
    models["xgb_mlp"] = ref["xgb_mlp"]
    for folder in sorted((out / "fits").glob("*__*")):
        seeds = sorted(folder.glob("seed*/predictions.npz"))
        if not seeds:
            continue
        name = folder.name
        fits = []
        for p in seeds:
            with np.load(p, allow_pickle=False) as z:
                idx = md._align(z["row_ids"].astype(str), val["row_ids"])
                st = json.loads((p.parent / "settings.json").read_text())
                fits.append((z["raw"][idx], z["decoded"][idx], np.asarray(st["scale"])))
                settings.setdefault(name, []).append(st)
        models[name] = fits
        labels[name] = label(*name.split("__"))
    names, counts = sc.source_draws(val["source_ids"], BOOTS, BOOT_SEED)
    res = sc.evaluate(models, truth, names, counts)
    t2 = rp_read(paper / "table2.csv")
    check = abs(res["xgb_mlp"]["point"]["eC_rmse"] - float(next(r for r in t2 if r["family"] == "xgb_mlp")["eC_rmse"]))
    if check > 1e-12:
        raise SystemExit(f"recomputed xgb_mlp eC RMSE differs from table2.csv by {check}")
    rows = [dict(r) for r in t2]
    for name in labels:
        r = res[name]
        sm = sc.summary(r, BOOTS)
        d = sc.paired(r, res["xgb_mlp"], "eC_rmse")
        rows.append(dict(family=labels[name], eC_rmse=sm["eC_rmse"]["value"], eC_r2=sm["eC_r2"]["value"],
                         J=sm["J"]["value"], macro_f1_mean=sm["macro_f1_mean"]["value"],
                         macro_f1_any=sm["macro_f1_any"]["value"], eC_rmse_lo=sm["eC_rmse"]["lo"],
                         eC_rmse_hi=sm["eC_rmse"]["hi"], eC_rmse_seed_min=min(sm["eC_rmse"]["seeds"]),
                         eC_rmse_seed_max=max(sm["eC_rmse"]["seeds"]), delta_vs_candidate=d["value"],
                         delta_lo=d["lo"], delta_hi=d["hi"], seeds=len(models[name]),
                         J_seed_min=min(sm["J"]["seeds"]), J_seed_max=max(sm["J"]["seeds"])))
    rp.write_csv(out / "table2_image_models.csv", rows)
    rp.write_csv(out / "supplement_image_models.csv", [dict(family=labels[n], metric=k, **v) for n in labels
                                                        for k, v in sc.summary(res[n], BOOTS).items()])
    # Training curves.
    curves = out / "curves"
    curves.mkdir(exist_ok=True)
    for name, sts in settings.items():
        fig, ax = plt.subplots(figsize=(5, 3))
        for st in sts:
            for tr in st["trials"]:
                e = [h["epoch"] for h in tr["history"]]
                ax.plot(e, [h["inner_J"] for h in tr["history"]], label=f"seed {st['seed']} lr x{tr['lr_scale']:g}")
        ax.set_xlabel("epoch"); ax.set_ylabel("inner hold-out J"); ax.set_yscale("log"); ax.legend(fontsize=6)
        fig.tight_layout(); fig.savefig(curves / f"{name}.png", dpi=110); plt.close(fig)
    write_html(out, rows, settings, labels)
    print("REPORT", out / "report.html")


def rp_read(path):
    import csv
    with open(path) as f:
        return list(csv.DictReader(f))


def write_html(out, rows, settings, labels):
    info = json.loads((out / "cache" / "cache.json").read_text())
    smoke = sorted((out / "smoke").glob("*/seed*/settings.json")) if (out / "smoke").exists() else []
    f = lambda v, d=4: "" if v in (None, "") else (f"{float(v):.{d}g}" if not isinstance(v, int) else str(v))
    def delta(r):
        if r["delta_vs_candidate"] in (None, ""):
            return ""
        return f"{float(r['delta_vs_candidate']):+.4f} [{float(r['delta_lo']):+.4f}, {float(r['delta_hi']):+.4f}]"
    head = ["family", "eC RMSE", "95% interval", "seed range", "R²", "J", "J seed range", "macro F1 mean",
            "macro F1 any", "ΔeC RMSE vs xgb_mlp [95%]"]
    body = "".join(
        f"<tr><td>{html.escape(r['family'])}</td><td>{f(r['eC_rmse'])}</td><td>{f(r['eC_rmse_lo'])}–{f(r['eC_rmse_hi'])}</td>"
        f"<td>{f(r['eC_rmse_seed_min'])}–{f(r['eC_rmse_seed_max'])}</td><td>{f(r['eC_r2'])}</td><td>{f(r['J'])}</td>"
        f"<td>{f(r.get('J_seed_min'))}{'–' if r.get('J_seed_min') else ''}{f(r.get('J_seed_max'))}</td>"
        f"<td>{f(r['macro_f1_mean'])}</td><td>{f(r['macro_f1_any'])}</td>"
        f"<td>{delta(r)}</td></tr>"
        for r in rows)
    fit_rows = "".join(
        f"<tr><td>{html.escape(labels[n])}</td><td>{s['seed']}</td><td>{s['chosen_lr_scale']:g}</td>"
        f"<td>{s['best_epoch']}</td><td>{s['inner_J']:.4f}</td><td>{', '.join(f'x{t['lr_scale']:g}: {t['inner_J']:.4f} (ep {t['best_epoch']})' for t in s['trials'])}</td>"
        f"<td>{s['seconds'] / 60:.1f}</td><td>{html.escape(s['device'])}</td></tr>"
        for n, sts in settings.items() for s in sts)
    stats = "".join(f"<tr><td>{c}</td><td>{v['mean']:.4f}</td><td>{v['std']:.4f}</td></tr>"
                    for c, v in info["statistics"].items())
    sm = "".join(f"<li>{html.escape(str(p.parent.parent.name))}: " + ", ".join(
        f"epoch {h['epoch']}: {h['train_seconds']:.1f} s train + {h['eval_seconds']:.1f} s eval, peak GPU {h['peak_gpu_gb']:.1f} GB"
        for h in json.loads(p.read_text())["trials"][0]["history"]) + f" (fit rows {json.loads(p.read_text())['inner']['fit_rows']})</li>"
        for p in smoke)
    notes = (out / "notes.html").read_text() if (out / "notes.html").exists() else ""
    curves = "".join(f"<figure><img src='curves/{n}.png'><figcaption>{html.escape(labels[n])}</figcaption></figure>"
                     for n in settings)
    doc = f"""<!DOCTYPE html><html><head><meta charset=utf-8><title>Image models on v220</title>
<style>body{{font-family:sans-serif;max-width:1100px;margin:2em auto;line-height:1.4}}table{{border-collapse:collapse;font-size:12px;margin:.6em 0}}
td,th{{border:1px solid #ccc;padding:2px 6px}}figure{{display:inline-block;margin:4px}}code{{font-size:12px}}</style></head><body>
<h1>Image models on v220: CNN and DINOv2 against the PICK4 families</h1>
<p>Spec <code>docs/image_model_comparison_v220.md</code>; code <code>ml/image_models.py</code>. Train (154 templates,
13,090 cases) → validation (33 templates, 2,805 cases), rows of <code>ml.paper_final.model.load_split</code>; 11 outputs,
target scales $s$ from all training rows (<code>ml.multitask.scales</code>), loss $J$ (fit_mlp's loss), scores with
<code>ml.paper_final.scores</code> and the same {BOOTS} source-bootstrap draws (seed {BOOT_SEED}) as
<code>paper-final-v220/validation/table2.json</code>; the five families and the constant are copied from
<code>table2.csv</code> (recomputed xgb_mlp eC RMSE matches it exactly); the paired ΔeC RMSE uses the saved xgb_mlp
validation predictions (not refitted). No test scoring.</p>
{notes}
<h2>Table 2 with the image models</h2><table><tr>{''.join(f'<th>{h}</th>' for h in head)}</tr>{body}</table>
<p>CSV: <code>table2_image_models.csv</code>; per-output scores: <code>supplement_image_models.csv</code>.</p>
<h2>Fits</h2><table><tr><th>model</th><th>seed</th><th>chosen lr scale</th><th>best epoch</th><th>inner J</th>
<th>learning-rate trials (inner J, best epoch)</th><th>minutes</th><th>GPU</th></tr>{fit_rows}</table>
<h2>Input cache</h2><p>Hash <code>{info['hash']}</code> (train {info['splits']['train']['sha256'][:16]}…, val
{info['splits']['val']['sha256'][:16]}…). {html.escape(info['scaling'])}. Image scale $s=\\max(\\max_\\Omega|I|,\\sigma_{{\\rm NA}})$ from the restored-image pixels over the support
<code>valid</code> (the feature table has no $s$ column: <code>sigma_sNA_units</code> is the residual scaled MAD over
σ_NA); $s/\\sigma_{{\\rm NA}}$ train min/median/max {', '.join(f'{v:.3g}' for v in info['splits']['train']['s_over_sigma_NA'])}.
All products present (<code>cache/missing_products.json</code> empty).</p>
<table><tr><th>channel</th><th>training mean</th><th>training std</th></tr>{stats}</table>
<h2>Smoke run</h2><ul>{sm}</ul>
<h2>Training curves (inner hold-out J)</h2>{curves}
</body></html>"""
    (out / "report.html").write_text(doc)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("cache", "smoke", "fit", "report"))
    ap.add_argument("--output", default="ml/runs/image-models-v220")
    ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--model", choices=MODELS, default="resnet_all")
    ap.add_argument("--channels", choices=tuple(CHANNEL_SETS), default="all")
    ap.add_argument("--seed", type=int, default=45)
    ap.add_argument("--lr-scales", default=",".join(f"{v:g}" for v in LR_SCALES))
    ap.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--patience", type=int, default=PATIENCE)
    a = ap.parse_args()
    dict(cache=stage_cache, smoke=lambda a: stage_fit(a, smoke=True), fit=stage_fit, report=stage_report)[a.stage](a)


if __name__ == "__main__":
    main()
