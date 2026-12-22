"""Training loop for one (model, input variant, seed) run.

  loss        cross-entropy with CLASS WEIGHTS w_k = N / (K * n_k) (inverse class frequency
              on the training images), so the small Normal class (29 images) is not ignored
  optimiser   AdamW (Adam with decoupled weight decay), cosine learning-rate decay
  selection   after every epoch: macro-F1 on the VALIDATION group representatives; the epoch
              with the best value is kept (checkpoint), training stops after `patience`
              epochs without improvement (early stopping), but never before `min_epochs`
              (default 0): with ~90 validation scans one or two flipped predictions move
              macro-F1 by ~0.1, so a lucky early epoch could otherwise end training while
              the network is still under-trained. The test set is never used here,
              only predicted once with the selected checkpoint at the end.
  outputs     outputs/phase5/runs/<model>_<variant>_s<seed>/
                history.csv     loss / accuracy / macro-F1 per epoch
                pred_val.csv, pred_test.csv   class probabilities per image
                meta.json       best epoch, timing, settings
              outputs/checkpoints/<run>.pt  (git-ignored)
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

from .data import UltrasoundDataset
from .nets import build_model


def seed_everything(seed: int) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    g = torch.Generator()
    g.manual_seed(seed)
    return g


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    probs, idx, loss_sum, n = [], [], 0.0, 0
    for x, y, i in loader:
        logits = model(x)
        loss_sum += nn.functional.cross_entropy(logits, y, reduction="sum").item()
        n += len(y)
        probs.append(torch.softmax(logits, 1).numpy())
        idx.append(i.numpy())
    return np.concatenate(probs), np.concatenate(idx), loss_sum / max(n, 1)


def run_name(model: str, variant: str, seed: int) -> str:
    return f"{model}_{variant}_s{seed}"


def train_run(cfg: dict, model_name: str, variant: str, seed: int, log=print) -> Path:
    out = cfg["paths"]["outputs"] / "phase5" / "runs" / run_name(model_name, variant, seed)
    ck_dir = cfg["paths"]["outputs"] / "checkpoints"
    ck = ck_dir / f"{out.name}.pt"
    # finished = results AND weights exist (a fresh clone has the results but not the weights)
    if (out / "meta.json").exists() and ck.exists():
        log(f"skip {out.name} (done)")
        return out
    out.mkdir(parents=True, exist_ok=True)
    ck_dir.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").unlink(missing_ok=True)   # written again at the end: an interrupted run is not "done"
    hp = cfg["phase5"]["models"][model_name]
    p5 = cfg["phase5"]
    g = seed_everything(seed)

    splits = {s: pd.read_csv(cfg["paths"]["splits"] / f"{s}.csv") for s in ("train", "val", "test")}
    val_rep = splits["val"][splits["val"]["group_rep"]]
    ds_tr = UltrasoundDataset(splits["train"], cfg, variant, train=True, size=p5["image_size"])
    ds_va = UltrasoundDataset(val_rep, cfg, variant, train=False, size=p5["image_size"])
    ds_te = UltrasoundDataset(splits["test"], cfg, variant, train=False, size=p5["image_size"])
    dl_tr = DataLoader(ds_tr, batch_size=p5["batch_size"], shuffle=True, generator=g, num_workers=0)
    dl_va = DataLoader(ds_va, batch_size=64, shuffle=False, num_workers=0)
    dl_te = DataLoader(ds_te, batch_size=64, shuffle=False, num_workers=0)

    n_cls = len(cfg["class_names"])
    counts = np.bincount(ds_tr.labels, minlength=n_cls)
    weights = torch.tensor(len(ds_tr) / (n_cls * counts), dtype=torch.float32)
    model = build_model(model_name, n_cls)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=hp["max_epochs"])
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    hist, best, best_ep, wait = [], -1.0, -1, 0
    t_start = time.perf_counter()
    for ep in range(1, hp["max_epochs"] + 1):
        model.train()
        t0, tl, tc, tn = time.perf_counter(), 0.0, 0, 0
        for x, y, _ in dl_tr:
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            tl += loss.item() * len(y)
            tc += (logits.argmax(1) == y).sum().item()
            tn += len(y)
        sched.step()
        pv, iv, vloss = predict(model, dl_va)
        yv = ds_va.labels[iv]
        f1 = f1_score(yv, pv.argmax(1), average="macro")
        hist.append({"epoch": ep, "train_loss": tl / tn, "train_acc": tc / tn, "val_loss": vloss,
                     "val_acc": float((pv.argmax(1) == yv).mean()), "val_macro_f1": f1,
                     "lr": sched.get_last_lr()[0], "sec": time.perf_counter() - t0})
        pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
        log(f"{out.name} ep {ep:2d}  train loss {tl / tn:.3f} acc {tc / tn:.3f} | "
            f"val loss {vloss:.3f} macro-F1 {f1:.3f} ({time.perf_counter() - t0:.0f}s)")
        if f1 > best:
            best, best_ep, wait = f1, ep, 0
            torch.save(model.state_dict(), ck)
        else:
            wait += 1
            if wait >= hp["patience"] and ep >= hp.get("min_epochs", 0):
                break

    model.load_state_dict(torch.load(ck, weights_only=True))
    for name, ds, dl in (("val", ds_va, dl_va), ("test", ds_te, dl_te)):
        pr, ix, _ = predict(model, dl)
        d = ds.df.iloc[ix][["rel_path", "source", "label", "class_name", "group", "group_rep"]].copy()
        for k in range(n_cls):
            d[f"p{k}"] = pr[:, k]
        d["pred"] = pr.argmax(1)
        d.to_csv(out / f"pred_{name}.csv", index=False)
    (out / "meta.json").write_text(json.dumps({
        "model": model_name, "variant": variant, "seed": seed, "best_epoch": best_ep,
        "best_val_macro_f1": best, "epochs_run": len(hist), "minutes": (time.perf_counter() - t_start) / 60,
        "class_weights": weights.tolist(), "hyperparameters": hp, "image_size": p5["image_size"],
        "torch_threads": torch.get_num_threads()}, indent=2))
    return out
