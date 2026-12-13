"""Physical (phone-captured) test set: new genuine signatures + printed AI signatures.

Re-trains the 5 fold models of each configuration with exactly the pipeline's code,
protocol, folds and seed, then scores every phone photo. A printed AI signature is
scored by the fold model whose training data did not contain its digital original;
new genuine signatures are scored by the mean of the 5 fold models.

Run from revision_qpain2027/:  python physical_eval.py
Resumable: finished configurations are skipped.
"""
import os
import sys
import json
import time
import hashlib
from pathlib import Path

os.environ.setdefault("SIGDET_STAGES", "none")
os.environ.setdefault("SIGDET_DATA", "../dataset")
os.environ.setdefault("SIGDET_OUT", "local_physical")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier

import sigdet_pipeline as P

OUT = P.OUT_DIR
ROOT = P.DATA_ROOT
K = P.CFG["n_folds"]
RUNS = OUT / "phys_runs.jsonl"
PREDS = OUT / "phys_preds.csv"
T0 = time.time()

pm = pd.read_csv(ROOT / "physical_metadata.csv", keep_default_na=False)
NP = len(pm)
YP = pm.label.values.astype(int)
print(f"physical images: {NP}", pm.groupby("generator").size().to_dict())

# ---- which fold model may score each printed AI image ----
md5_to_idx = dict(zip(P.meta.md5, range(P.N)))


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


SRC_IDX = np.array([md5_to_idx.get(md5(ROOT / s), -1) if s else -1 for s in pm.source_rel])
SRC_FOLD = np.where(SRC_IDX >= 0, P.FOLD[np.clip(SRC_IDX, 0, None)], -1)
missing = (pm.label == 1) & (SRC_IDX < 0)
print("printed AI images without a matching dataset original:", int(missing.sum()))

# bootstrap groups: volunteer for genuine, original writer / GPT name for prints
GROUPS = np.where(pm.label == 0, "V:" + pm.subject.astype(str),
                  np.where(SRC_IDX >= 0, "P:" + P.meta.group.values[np.clip(SRC_IDX, 0, None)], "F:" + pm.file))


# ---- views and statistics for the phone photos ----
def load_phys(f):
    return np.asarray(ImageOps.exif_transpose(Image.open(ROOT / f)).convert("RGB"))


cache = P.CACHE_DIR / "physical_views.npz"
fcache = OUT / "physical_stat_features.csv"
if cache.exists() and fcache.exists():
    PV = dict(np.load(cache))
    PF = pd.read_csv(fcache)
else:
    PV = {v: [] for v in P.VIEW_FNS}
    rows = []
    for i, f in enumerate(pm.file):
        rgb = load_phys(f)
        gray = P.rgb_to_l(rgb)
        r = {"idx": i, "source": "raw", **P.stat_features(gray, rgb)}
        rows.append(r)
        for v, fn in P.VIEW_FNS.items():
            img = fn(gray)
            PV[v].append(img)
            rows.append({"idx": i, "source": v, **P.stat_features(img)})
    PV = {v: np.stack(x) for v, x in PV.items()}
    PF = pd.DataFrame(rows)
    np.savez(cache, **PV)
    PF.to_csv(fcache, index=False)


def view_orig_crop(gray):
    """Conventional orig view after a tight Otsu ink crop (its own crop fails on grey phone paper)."""
    m = P.ink_mask(gray)
    ys, xs = np.nonzero(m)
    pad = 10
    g = gray[max(0, ys.min() - pad):ys.max() + pad + 1, max(0, xs.min() - pad):xs.max() + pad + 1]
    return P.view_orig(np.ascontiguousarray(g))


if "orig_crop" not in PV:
    PV["orig_crop"] = np.stack([view_orig_crop(P.rgb_to_l(load_phys(f))) for f in pm.file])
    PF = pd.concat([PF, pd.DataFrame([{"idx": i, "source": "orig_crop", **P.stat_features(PV["orig_crop"][i])}
                                      for i in range(NP)])], ignore_index=True)
    np.savez(cache, **PV)
    PF.to_csv(fcache, index=False)
TRAIN_VIEW = {"orig_crop": "orig"}          # physical view -> view the models were trained on
print("physical views ready")


def save_views_figure():
    picks = [0, 30, 60] + list(np.where(pm.generator == "Gemini")[0][:2]) + \
            list(np.where(pm.generator == "GPT")[0][:2]) + list(np.where(pm.generator == "Qwen")[0][:2])
    S = P.S
    cols = ["orig", "orig_crop", "binary", "stroke"]
    canvas = Image.new("L", (S * (len(cols) + 1), S * len(picks)), 255)
    for r, i in enumerate(picks):
        ph = ImageOps.exif_transpose(Image.open(ROOT / pm.file[i])).convert("L")
        ph.thumbnail((S, S))
        canvas.paste(ph, (0, r * S))
        for c, v in enumerate(cols):
            canvas.paste(Image.fromarray(PV[v][i]), ((c + 1) * S, r * S))
    canvas.save(OUT / "fig_physical_views.png")


save_views_figure()


# ---- run bookkeeping ----
def done():
    return set(pd.read_json(RUNS, lines=True).key) if RUNS.exists() else set()


def save(key, fold, p_phys, extra=None):
    pd.DataFrame(dict(key=key, fold=fold, pidx=np.arange(NP), prob=np.round(p_phys, 5))).to_csv(
        PREDS, mode="a", header=not PREDS.exists(), index=False)
    with open(RUNS, "a") as fh:
        fh.write(json.dumps(dict(key=key, fold=fold, **(extra or {})), default=float) + "\n")


# ---- 1. shortcut probe ----
def run_probe():
    d = done()
    for src in ["raw", "orig", "orig_crop", "binary", "stroke"]:
        X = P.FEATS[P.FEATS.source == TRAIN_VIEW.get(src, src)].sort_values("idx").drop(columns=["idx", "source"]).dropna(axis=1, how="all")
        Xp = PF[PF.source == src].sort_values("idx")[X.columns].fillna(0).values
        X = X.fillna(0).values
        for name in ["probe_lr", "probe_hgb"]:
            for f in range(K):
                key = f"{name}|{src}|f{f}"
                if key in d:
                    continue
                tr, va, te = P.split_indices(f, "ID", P.CFG["fold_seed"] + f)
                tr = np.concatenate([tr, va])
                clf = (make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced"))
                       if name == "probe_lr" else
                       HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, class_weight="balanced",
                                                      random_state=0))
                clf.fit(X[tr], P.Y[tr])
                save(key, f, clf.predict_proba(Xp)[:, 1],
                     dict(test_auc=P.auc_fast(P.Y[te], clf.predict_proba(X[te])[:, 1])))
    print("probe done")


# ---- 2. CLIP linear probe ----
def clip_phys(view):
    path = P.CACHE_DIR / f"clip_phys_{P.CFG['clip_model'].replace('/', '_')}_{view}.npy"
    if path.exists():
        return np.load(path)
    from transformers import CLIPModel, CLIPImageProcessor
    model = CLIPModel.from_pretrained(P.CFG["clip_model"]).to(P.DEVICE).eval()
    proc = CLIPImageProcessor.from_pretrained(P.CFG["clip_model"])
    out = []
    with torch.no_grad():
        for k in range(0, NP, 32):
            ims = [Image.fromarray(a).convert("RGB") for a in PV[view][k:k + 32]]
            e = model.get_image_features(pixel_values=proc(images=ims, return_tensors="pt")["pixel_values"].to(P.DEVICE))
            if not torch.is_tensor(e):
                e = e.pooler_output if getattr(e, "pooler_output", None) is not None else e[0]
            out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy())
    E = np.concatenate(out)
    np.save(path, E)
    return E


def run_clip():
    d = done()
    for v in ["orig", "orig_crop", "binary", "stroke"]:
        if all(f"clip_lp|{v}|f{f}" in d for f in range(K)):
            continue
        E, Ep = P.clip_embeddings(TRAIN_VIEW.get(v, v)), clip_phys(v)
        for f in range(K):
            key = f"clip_lp|{v}|f{f}"
            if key in d:
                continue
            tr, va, te = P.split_indices(f, "ID", P.CFG["fold_seed"] + f)
            tr = np.concatenate([tr, va])
            clf = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced").fit(E[tr], P.Y[tr])
            save(key, f, clf.predict_proba(Ep)[:, 1], dict(test_auc=P.auc_fast(P.Y[te], clf.predict_proba(E[te])[:, 1])))
    print("clip done")


# ---- 3. external detectors on the raw phone photos ----
def run_external():
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    d = done()
    for name in P.CFG["external_detectors"]:
        key = f"ext:{name}|raw|all"
        if key in d:
            continue
        try:
            proc = AutoImageProcessor.from_pretrained(name)
            model = AutoModelForImageClassification.from_pretrained(name).to(P.DEVICE).eval()
        except Exception as e:
            print("skip", name, e)
            continue
        ids = P.ai_label_ids(model.config.id2label)
        probs = []
        with torch.no_grad():
            for k in range(0, NP, 16):
                ims = [Image.fromarray(load_phys(f)) for f in pm.file[k:k + 16]]
                inp = {a: b.to(P.DEVICE) for a, b in proc(images=ims, return_tensors="pt").items()}
                probs.append(torch.softmax(model(**inp).logits.float(), -1)[:, ids].sum(1).cpu().numpy())
        save(key, -1, np.concatenate(probs))
        del model
    print("external done")


# ---- 4. CNNs ----
def run_cnns(models, views):
    d = done()
    for v in views:
        for m in models:
            for f in range(K):
                key = f"{m}|{v}|f{f}"
                if key in d:
                    continue
                t = time.time()
                tr, va, te = P.split_indices(f, "ID", P.CFG["fold_seed"] + f)
                model, norm, info = P.train_one(m, v, tr, va, seed=0)
                p_te = P.predict(model, torch.from_numpy(P.VIEWS[v][te]), norm)
                p_ph = P.predict(model, torch.from_numpy(PV[v]), norm)
                save(key, f, p_ph, dict(test_auc=P.auc_fast(P.Y[te], p_te), **info, seconds=round(time.time() - t)))
                if v == "orig":
                    save(f"{m}|orig_crop|f{f}", f, P.predict(model, torch.from_numpy(PV["orig_crop"]), norm))
                print(f"{key}: fold test AUC {P.auc_fast(P.Y[te], p_te):.3f}, "
                      f"{time.time() - t:.0f}s, total {(time.time() - T0) / 60:.0f} min", flush=True)
                del model
                if P.DEVICE.type == "mps":
                    torch.mps.empty_cache()


# ---- summary ----
def combine():
    pr = pd.read_csv(PREDS)
    out = {}
    for key_base, d in pr.assign(base=pr.key.str.rsplit("|", n=1).str[0]).groupby("base"):
        if (d.fold == -1).all():
            out[key_base] = d.sort_values("pidx").prob.values
            continue
        M = d.pivot_table(index="pidx", columns="fold", values="prob").reindex(range(NP))
        if M.shape[1] < K:
            continue
        M = M.values
        out[key_base] = np.where(SRC_FOLD >= 0, M[np.arange(NP), np.clip(SRC_FOLD, 0, K - 1)], M.mean(1))
    return out


def summarise():
    rows = []
    for key, p in combine().items():
        method, view = key.split("|")[:2]
        subs = {"all": np.ones(NP, bool)}
        for g in P.AI_GENS:
            subs[g] = (pm.generator == "Human").values | (pm.generator == g).values
        for sub, mask in subs.items():
            y, q, grp = YP[mask], p[mask], GROUPS[mask]
            r = dict(method=method, view=view, subset=sub, **P.metrics(y, q))
            ci = P.cluster_boot(y, q, grp, P.BOOT_FNS, 1000)
            for k2, (lo, hi) in ci.items():
                r[k2 + "_lo"], r[k2 + "_hi"] = lo, hi
            rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "physical_summary.csv", index=False)
    a = S[S.subset == "all"].sort_values(["view", "auc"], ascending=[True, False])
    lines = ["# Physical (phone) test: 100 new genuine (30 volunteers) + 100 printed AI", "",
             "| method | view | AUC [95% CI] | human recall | AI recall | bal. acc |", "|---|---|---|---|---|---|"]
    for _, r in a.iterrows():
        lines.append(f"| {r.method} | {r['view']} | {r.auc:.3f} [{r.auc_lo:.2f}, {r.auc_hi:.2f}] | "
                     f"{r.human_recall:.3f} [{r.human_recall_lo:.2f}, {r.human_recall_hi:.2f}] | "
                     f"{r.ai_recall:.3f} | {r.bal_acc:.3f} |")
    lines += ["", "## Per generator: AUC / AI recall", ""]
    g = S[S.subset != "all"].pivot_table(index=["view", "method"], columns="subset", values=["auc", "ai_recall"]).round(3)
    lines.append(P.md(g))
    runs = pd.read_json(RUNS, lines=True)
    rep = runs[runs.fold >= 0].assign(base=runs.key.str.rsplit("|", n=1).str[0]).groupby("base").test_auc.mean().round(3)
    lines += ["", "## Re-trained fold models: mean fold test AUC on the digital data (compare with Kaggle)", "",
              P.md(rep.to_frame())]
    (OUT / "PHYSICAL_RESULTS.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("all", "fast"):
        run_probe()
        run_clip()
        run_external()
    if stage in ("all", "cnn"):
        run_cnns(["resnet18", "densenet121", "custom_cnn"], ["stroke", "orig"])
        run_cnns(["resnet18", "densenet121", "custom_cnn"], ["binary"])
        run_cnns(["efficientnet_b0", "mobilenet_v2"], ["stroke", "orig"])
    summarise()
