# %% [markdown]
# # AI-generated Bengali signature detection: revision experiments
#
# One script, run top to bottom on a Kaggle GPU (T4 or P100). Every stage writes
# into `OUT_DIR` and is resumable, so a crashed or timed-out session can be
# continued by attaching the previous output as an input dataset.
#
# Stages:
# 1. metadata, MD5 de-duplication, writer/name-grouped 5-fold split
# 2. preprocessing into four views (orig, binary, stroke, bgonly) and three
#    symmetric degradations (scan, printscan, camera)
# 3. shortcut probe: hand-crafted image statistics + LR / gradient boosting
# 4. CNNs (5 architectures, one training protocol): in-distribution 5-fold CV
#    and leave-one-generator-out (LOGO) on the same folds
# 5. CLIP linear probe (UnivFD-style) on the same folds
# 6. external zero-shot detectors on the same images
# 7. Grad-CAM attention statistics
# 8. optional: physical print/scan/phone test set
# 9. summary tables with cluster-bootstrap 95% CIs
#
# Requirements on Kaggle: GPU accelerator ON, Internet ON.

# %%
import os, sys, json, time, math, random, shutil, hashlib, warnings, unicodedata, re, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import cv2
from scipy.stats import rankdata
from skimage.morphology import skeletonize

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier

warnings.filterwarnings("ignore")
Image.MAX_IMAGE_PIXELS = None

# %% [markdown]
# ## Configuration

# %%
QUICK = os.environ.get("SIGDET_QUICK", "0") == "1"      # local smoke test only
STAGES = os.environ.get("SIGDET_STAGES", "all")          # e.g. "none" to only load data + views


def want(stage):
    return STAGES == "all" or stage in STAGES.split(",")
ON_KAGGLE = Path("/kaggle/working").exists()


def find_dataset_root():
    """Find the folder that contains both `genuine/` and `AI/`."""
    env = os.environ.get("SIGDET_DATA")
    if env:
        return Path(env)
    starts = [Path("/kaggle/input")] if ON_KAGGLE else [Path("../dataset"), Path("dataset"), Path(".")]
    for s in starts:
        if not s.exists():
            continue
        if (s / "genuine").is_dir() and (s / "AI").is_dir():
            return s
        for depth in range(1, 5):
            for p in s.glob("/".join(["*"] * depth)):
                if p.is_dir() and (p / "genuine").is_dir() and (p / "AI").is_dir():
                    return p
    raise FileNotFoundError("Could not find a folder containing genuine/ and AI/")


def find_file(name):
    """Search the dataset root and /kaggle/input for an optional helper file."""
    roots = [DATA_ROOT] + ([Path("/kaggle/input")] if ON_KAGGLE else [])
    for r in roots:
        if (r / name).exists():
            return r / name
        hits = sorted(r.glob(f"**/{name}")) if r.exists() else []
        if hits:
            return hits[0]
    return None


DATA_ROOT = find_dataset_root()
OUT_DIR = Path(os.environ.get("SIGDET_OUT", "/kaggle/working/results" if ON_KAGGLE else "revision_results"))
CKPT_DIR = OUT_DIR.parent / "ckpt" if ON_KAGGLE else OUT_DIR / "ckpt"
CACHE_DIR = OUT_DIR.parent / "cache" if ON_KAGGLE else OUT_DIR / "cache"
for d in (OUT_DIR, CKPT_DIR, CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)


def resume_from_previous_output():
    """On Kaggle, copy results/ckpt/cache from a previous version of this notebook
    that was attached as an input, so finished runs are skipped."""
    if not ON_KAGGLE or (OUT_DIR / "runs.jsonl").exists():
        return
    prev = [p.parent for p in Path("/kaggle/input").glob("**/results/runs.jsonl")]
    if not prev:
        return
    src = max(prev, key=lambda p: sum(1 for _ in open(p / "runs.jsonl")))
    print("resuming from", src)
    shutil.copytree(src, OUT_DIR, dirs_exist_ok=True)
    for name, dst in (("ckpt", CKPT_DIR), ("cache", CACHE_DIR)):
        if (src.parent / name).exists():
            shutil.copytree(src.parent / name, dst, dirs_exist_ok=True)


resume_from_previous_output()

CFG = dict(
    n_folds=5,
    fold_seed=2027,
    img_size=224,
    models=["custom_cnn", "resnet18", "efficientnet_b0", "mobilenet_v2", "densenet121"],
    main_views=["orig", "stroke"],          # full grid (ID + LOGO, all models)
    extra_views=["binary"],                 # ID all models, LOGO for custom_cnn + resnet18
    extra_seeds=[1, 2],                     # repeat ID runs for orig + stroke
    batch_size=32,
    max_epochs=30,
    patience=6,
    warmup_epochs=3,                        # head-only epochs for pretrained models
    lr_head=1e-3,
    lr_finetune=1e-4,
    lr_custom=1e-3,
    weight_decay=1e-4,
    max_hours=float(os.environ.get("SIGDET_MAX_HOURS", "11.0")),
    save_ckpt=True,
    clip_model="openai/clip-vit-large-patch14",
    external_detectors=[
        "delpot/steganograph-ia-detector",
        "Smogy/SMOGY-Ai-images-detector",
        "umm-maybe/AI-image-detector",
        "Organika/sdxl-detector",
    ],
    degradations=["scan", "printscan", "camera"],
    n_boot=1000,
)

if QUICK:
    CFG.update(models=["custom_cnn", "resnet18"], extra_seeds=[], max_epochs=2, patience=2,
               warmup_epochs=1, clip_model=os.environ.get("SIGDET_CLIP", "openai/clip-vit-base-patch32"),
               external_detectors=CFG["external_detectors"][:1], n_boot=50, batch_size=16)

GEN_ORDER = ["Human", "Gemini", "Qwen", "GPT"]
AI_GENS = ["Gemini", "Qwen", "GPT"]
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
T0 = time.time()

print("dataset root :", DATA_ROOT)
print("output dir   :", OUT_DIR)
print("quick mode   :", QUICK)

# %% [markdown]
# ## 1. Metadata, de-duplication and grouped folds
#
# * Genuine, Gemini and Qwen images are grouped by writer folder. Folder N of
#   Gemini/Qwen was generated from the genuine signatures in genuine folder N.
# * GPT images are grouped by the *name* written in the signature
#   (`gpt_names.csv`), so the same name never appears in two folds.
# * Exact duplicates (MD5) are removed keeping the first copy in sorted folder
#   order; this keeps every person in the folder whose ID the AI folders use.

# %%
def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def norm_name(s):
    s = unicodedata.normalize("NFC", str(s)).strip().lower()
    return re.sub(r"\s+", " ", s)


def build_metadata(root):
    rows = []

    def add(path, label, gen, writer):
        rows.append(dict(rel=str(path.relative_to(root)), label=label, generator=gen, writer=writer))

    def folders(d):
        # numeric order matters: duplicated folders (gemini 9/10, genuine 24..29) must keep the
        # copy in the lower-numbered folder, which is the person the images actually show
        return sorted([p for p in d.iterdir() if p.is_dir()], key=lambda p: (0, int(p.name)) if p.name.isdigit() else (1, p.name))

    for wdir in folders(root / "genuine"):
        if wdir.is_dir():
            for f in sorted(wdir.iterdir()):
                if f.suffix.lower() in IMG_EXTS:
                    add(f, 0, "Human", wdir.name)
    for gen, sub in [("Gemini", "gemini"), ("Qwen", "qwen")]:
        gdir = root / "AI" / sub
        for wdir in folders(gdir):
            if wdir.is_dir():
                for f in sorted(wdir.iterdir()):
                    if f.suffix.lower() in IMG_EXTS:
                        add(f, 1, gen, wdir.name)
    for f in sorted((root / "AI" / "gpt").iterdir()):
        if f.suffix.lower() in IMG_EXTS:
            add(f, 1, "GPT", "")

    df = pd.DataFrame(rows)
    df["md5"] = [md5(root / r) for r in df.rel]
    n_raw = df.groupby("generator").size().to_dict()
    df = df.drop_duplicates("md5", keep="first").reset_index(drop=True)
    print("raw counts   :", n_raw)
    print("after dedup  :", df.groupby("generator").size().to_dict(), "total", len(df))

    # GPT grouping by written name
    names_csv = find_file("gpt_names.csv")
    df["name"] = ""
    if names_csv is not None:
        nm = pd.read_csv(names_csv, dtype=str, keep_default_na=False)
        nm.columns = [c.strip().lower() for c in nm.columns]
        nm["filename"] = nm["filename"].str.strip()
        nm = nm[nm["name"].str.strip() != ""]
        mp = dict(zip(nm["filename"], nm["name"].map(norm_name)))
        is_gpt = df.generator == "GPT"
        df.loc[is_gpt, "name"] = [mp.get(Path(r).name, "") for r in df.loc[is_gpt, "rel"]]
        missing = (is_gpt & (df.name == "")).sum()
        print(f"gpt_names.csv: {names_csv} | GPT images without a name: {missing}")
        gpt_grouping = "name" if missing == 0 else ("image" if missing == is_gpt.sum() else "name_partial")
    else:
        print("WARNING: gpt_names.csv not found; GPT is split image-by-image (weaker).")
        gpt_grouping = "image"

    def group_of(r):
        if r.generator != "GPT":
            return "W" + r.writer
        return "N:" + r["name"] if r["name"] else "I:" + Path(r.rel).name

    df["group"] = df.apply(group_of, axis=1)
    return df, gpt_grouping


def assign_folds(df, n_folds, seed):
    gen_code = df.generator.map({g: i for i, g in enumerate(GEN_ORDER)}).values
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.full(len(df), -1)
    for k, (_, te) in enumerate(sgkf.split(np.zeros(len(df)), gen_code, df.group.values)):
        fold[te] = k
    return fold


META_PATH = OUT_DIR / "metadata_folds.csv"
if META_PATH.exists():
    meta = pd.read_csv(META_PATH, keep_default_na=False, dtype={"writer": str, "name": str, "group": str})
    gpt_grouping = json.load(open(OUT_DIR / "run_info.json"))["gpt_grouping"]
    print("loaded", META_PATH)
else:
    meta, gpt_grouping = build_metadata(DATA_ROOT)
    meta["fold"] = assign_folds(meta, CFG["n_folds"], CFG["fold_seed"])
    meta.to_csv(META_PATH, index=False)
    json.dump(dict(gpt_grouping=gpt_grouping, cfg=CFG, data_root=str(DATA_ROOT)),
              open(OUT_DIR / "run_info.json", "w"), indent=2, default=str)

assert meta.groupby("group").fold.nunique().max() == 1, "a group spans two folds"
print(pd.crosstab(meta.fold, meta.generator)[GEN_ORDER])
print("groups per generator:", meta.groupby("generator").group.nunique().to_dict())
N = len(meta)
Y = meta.label.values.astype(int)
FOLD = meta.fold.values.astype(int)
GEN = meta.generator.values

# %% [markdown]
# ## 2. Preprocessing views and degradations
#
# * **orig**: the pipeline used in the first submission (grey, crop, border
#   background normalisation, aspect-preserving resize to 224, white pad).
# * **binary**: Otsu ink mask, tight crop, resize. Removes colour, paper
#   texture, anti-aliasing and JPEG noise; keeps stroke width.
# * **stroke**: binary mask -> skeleton (spurs pruned) -> fixed 2 px width.
#   Removes stroke width and pen/pressure cues as well; keeps only the pen
#   trajectory (letter shapes, layout, flourishes).
# * **bgonly**: the orig image with ink replaced by randomly sampled
#   background pixels. A model that still works on this is reading the paper,
#   not the signature.
#
# The degradations are applied identically to both classes *before*
# preprocessing: `scan` (mild blur/noise/JPEG), `printscan` (resolution loss,
# grey conversion, toner spread, paper texture, slight rotation, JPEG) and
# `camera` (perspective, uneven light, colour cast, blur, noise, JPEG).

# %%
S = CFG["img_size"]


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"))


def rgb_to_l(rgb):
    return np.asarray(Image.fromarray(rgb).convert("L"))


# ---- orig view: identical to the first submission's notebook 02 ----
def crop_to_content(img_gray, pad=10):
    arr = np.array(img_gray)
    t = np.clip(arr.mean() - arr.std() * 0.5, 200, 250)
    mask = arr < t
    if not mask.any():
        return img_gray
    ys, xs = np.where(mask)
    y0, y1 = max(0, ys.min() - pad), min(arr.shape[0], ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(arr.shape[1], xs.max() + pad)
    return img_gray.crop((x0, y0, x1, y1))


def normalize_background(img_gray, target_bg=255):
    arr = np.array(img_gray).astype(np.float32)
    h, w = arr.shape
    bh, bw = max(1, h // 20), max(1, w // 20)
    border = np.concatenate([arr[:bh].ravel(), arr[-bh:].ravel(), arr[:, :bw].ravel(), arr[:, -bw:].ravel()])
    est = np.median(border)
    if est < 1:
        return Image.fromarray(arr.astype(np.uint8))
    return Image.fromarray(np.clip(arr * (target_bg / est), 0, 255).astype(np.uint8))


def resize_with_padding(img_gray, size=S, fill=255):
    w, h = img_gray.size
    s = size / max(w, h)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    r = img_gray.resize((nw, nh), Image.LANCZOS)
    c = Image.new("L", (size, size), color=fill)
    c.paste(r, ((size - nw) // 2, (size - nh) // 2))
    return c


def cropped_normalised(gray_u8):
    img = Image.fromarray(gray_u8)
    return normalize_background(crop_to_content(img))


def view_orig(gray_u8):
    return np.asarray(resize_with_padding(cropped_normalised(gray_u8)))


# ---- binary / stroke views ----
def ink_mask(gray_u8):
    g = cv2.GaussianBlur(gray_u8, (3, 3), 0)
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = (g < t).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    min_area = max(10, int(1e-4 * m.size))
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    m = keep[lab]
    return m if m.any() else (g < t)


def fit_mask(mask, size, margin):
    ys, xs = np.nonzero(mask)
    m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    h, w = m.shape
    s = (size - 2 * margin) / max(h, w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    r = cv2.resize(m, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    c = np.zeros((size, size), np.float32)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    c[y0:y0 + nh, x0:x0 + nw] = r
    return c


_K8 = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.float32)
_ONES3 = np.ones((3, 3), np.uint8)


def _nbrs(x):
    return cv2.filter2D(x.astype(np.float32), -1, _K8, borderType=cv2.BORDER_CONSTANT)


def prune_spurs(sk, L):
    """Remove skeleton side-branches shorter than L px (Gonzalez & Woods pruning)."""
    x = sk.copy()
    for _ in range(L):
        x &= ~(x & (_nbrs(x) == 1))
    ends = x & (_nbrs(x) == 1)
    grow = ends.copy()
    for _ in range(L):
        grow = cv2.dilate(grow.astype(np.uint8), _ONES3).astype(bool) & sk
    out = x | grow
    # keep short isolated strokes and dots that pruning removed completely
    n, lab = cv2.connectedComponents(sk.astype(np.uint8), connectivity=8)
    if n > 1:
        survived = np.zeros(n, bool)
        survived[np.unique(lab[out])] = True
        out |= ~survived[lab] & sk
    return out


def view_binary(gray_u8):
    m = ink_mask(np.asarray(cropped_normalised(gray_u8)))
    ink = fit_mask(m, S, 8) > 0.35
    return np.where(ink, 0, 255).astype(np.uint8)


def view_stroke(gray_u8):
    m = ink_mask(np.asarray(cropped_normalised(gray_u8)))
    W = 2 * S
    work = fit_mask(m, W, 16) > 0.25
    work = cv2.morphologyEx(work.astype(np.uint8), cv2.MORPH_CLOSE, _ONES3).astype(bool)
    dist = cv2.distanceTransform(work.astype(np.uint8), cv2.DIST_L2, 3)
    sk = skeletonize(work)
    width = 2 * np.median(dist[sk]) if sk.any() else 2
    sk = prune_spurs(sk, int(np.clip(round(width), 2, 12)))
    sk224 = sk.reshape(S, 2, S, 2).max(axis=(1, 3))
    ink = cv2.dilate(sk224.astype(np.uint8), np.ones((2, 2), np.uint8)).astype(bool)   # fixed 2 px stroke
    return np.where(ink, 0, 255).astype(np.uint8)


def view_bgonly(orig_u8, seed):
    rng = np.random.default_rng(seed)
    m = ink_mask(orig_u8)
    m = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    out = orig_u8.copy()
    bg = orig_u8[~m]
    if bg.size and m.any():
        out[m] = rng.choice(bg, size=int(m.sum()))
    return out


VIEW_FNS = {"orig": view_orig, "binary": view_binary, "stroke": view_stroke}


# ---- symmetric degradations, applied to the raw RGB image ----
def _jpeg(rgb, q):
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def degrade(rgb, kind, seed):
    rng = np.random.default_rng(seed)
    h, w = rgb.shape[:2]
    k = max(w, h) / 1000.0                       # scale effects to image size
    x = rgb.astype(np.float32)
    if kind == "scan":
        x = cv2.GaussianBlur(x, (0, 0), 0.8 * k)
        x += rng.normal(0, 4, x.shape)
        return _jpeg(np.clip(x, 0, 255).astype(np.uint8), 75)
    if kind == "printscan":
        g = cv2.cvtColor(np.clip(x, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        g = 255 * (g / 255) ** 0.8                                       # toner darkening
        small = cv2.resize(g, (max(8, w // 2), max(8, h // 2)), interpolation=cv2.INTER_AREA)
        g = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        g = cv2.GaussianBlur(g, (0, 0), 1.2 * k)
        tex = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 6 * k)
        g = g * (1 - 0.04 * tex / (tex.std() + 1e-6)) + rng.normal(0, 6, g.shape)
        ang = rng.uniform(-1.5, 1.5)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        g = cv2.warpAffine(g, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=245)
        g = np.clip(g, 0, 255).astype(np.uint8)
        return _jpeg(np.stack([g] * 3, -1), 60)
    if kind == "camera":
        d = 0.03
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = src + rng.uniform(-d, d, (4, 2)).astype(np.float32) * np.float32([w, h])
        x = cv2.warpPerspective(x, cv2.getPerspectiveTransform(src, dst), (w, h),
                                borderMode=cv2.BORDER_REPLICATE)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        a = rng.uniform(0, 2 * np.pi)
        ramp = (np.cos(a) * xx / w + np.sin(a) * yy / h)
        light = 0.78 + 0.22 * (ramp - ramp.min()) / (np.ptp(ramp) + 1e-6)
        x = x * light[..., None] * np.float32([1.0, 0.97, 0.90])          # warm cast
        x = cv2.GaussianBlur(x, (0, 0), 1.0 * k)
        x += rng.normal(0, 7, x.shape)
        return _jpeg(np.clip(x, 0, 255).astype(np.uint8), 70)
    raise ValueError(kind)


# ---- hand-crafted statistics for the shortcut probe ----
def colorfulness(rgb):
    r, g, b = [rgb[..., i].astype(np.float32) for i in range(3)]
    rg, yb = np.abs(r - g), np.abs(0.5 * (r + g) - b)
    return float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def stat_features(gray, rgb=None):
    g = gray.astype(np.float32)
    h, w = g.shape
    bh, bw = max(1, int(h * 0.05)), max(1, int(w * 0.05))
    border = np.concatenate([g[:bh].ravel(), g[-bh:].ravel(), g[:, :bw].ravel(), g[:, -bw:].ravel()])
    ink = ink_mask(gray)
    n_ink = max(1, int(ink.sum()))
    bg_mean, ink_mean = float(np.median(border)), float(g[ink].mean())
    span = max(1.0, bg_mean - ink_mean)
    mid = ((g > ink_mean + 0.2 * span) & (g < bg_mean - 0.2 * span)).sum() / n_ink
    sk = skeletonize(ink)
    sw = n_ink / max(1, int(sk.sum()))
    ys, xs = np.nonzero(ink)
    bbox_h = ys.max() - ys.min() + 1
    edge = ink & ~cv2.erode(ink.astype(np.uint8), _ONES3).astype(bool)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    sharp = float(np.sqrt(gx ** 2 + gy ** 2)[edge].mean() / span) if edge.any() else 0.0
    ncomp = cv2.connectedComponents(ink.astype(np.uint8), connectivity=8)[0] - 1
    f = dict(bg_mean=bg_mean, bg_std=float(border.std()), ink_mean=ink_mean, ink_std=float(g[ink].std()),
             midtone_ratio=float(mid), stroke_w=float(sw), stroke_w_rel=float(sw / bbox_h),
             ink_frac=float(ink.mean()), edge_sharpness=sharp, n_components=float(ncomp))
    if rgb is not None:
        f.update(width=float(w), height=float(h), aspect=float(w / h), colorfulness=colorfulness(rgb))
    return f


def process_one(i):
    """All views, degraded views and statistics for one image (runs in worker processes)."""
    rgb = load_rgb(DATA_ROOT / meta.rel.iloc[i])
    gray = rgb_to_l(rgb)
    out = {"i": i, "feat_raw": stat_features(gray, rgb)}
    for v, fn in VIEW_FNS.items():
        out[v] = fn(gray)
        out["feat_" + v] = stat_features(out[v])
    out["bgonly"] = view_bgonly(out["orig"], seed=i)
    for k, kind in enumerate(CFG["degradations"]):
        dg = rgb_to_l(degrade(rgb, kind, seed=10_000 * (k + 1) + i))
        for v, fn in VIEW_FNS.items():
            out[f"{v}@{kind}"] = fn(dg)
    return out


VIEW_KEYS = ["orig", "binary", "stroke", "bgonly"] + [f"{v}@{d}" for d in CFG["degradations"] for v in VIEW_FNS]
CACHE_NPZ = CACHE_DIR / "views.npz"
FEAT_CSV = OUT_DIR / "stat_features.csv"

if CACHE_NPZ.exists() and FEAT_CSV.exists():
    VIEWS = dict(np.load(CACHE_NPZ))
    FEATS = pd.read_csv(FEAT_CSV)
    print("loaded cached views")
else:
    t = time.time()
    results = None
    if sys.platform.startswith("linux"):
        import multiprocessing as mp
        cv2.setNumThreads(0)                      # OpenCV threads + fork can deadlock
        pool = mp.get_context("fork").Pool(max(1, (os.cpu_count() or 2)))
        try:
            results = pool.map_async(process_one, range(N), chunksize=8).get(timeout=3600)
            pool.close()
        except Exception as e:
            print("parallel preprocessing failed, running serially:", repr(e))
            pool.terminate()
            results = None
    if results is None:
        results = []
        for i in range(N):
            results.append(process_one(i))
            if i % 250 == 0:
                print(f"  preprocessed {i}/{N}")
    results.sort(key=lambda r: r["i"])
    VIEWS = {k: np.stack([r[k] for r in results]).astype(np.uint8) for k in VIEW_KEYS}
    np.savez(CACHE_NPZ, **VIEWS)
    frames = []
    for src in ["raw", "orig", "binary", "stroke"]:
        f = pd.DataFrame([r["feat_" + src] for r in results])
        f.insert(0, "source", src)
        f.insert(0, "idx", np.arange(N))
        frames.append(f)
    FEATS = pd.concat(frames, ignore_index=True)
    FEATS.to_csv(FEAT_CSV, index=False)
    print(f"preprocessed {N} images in {time.time() - t:.0f}s")
    del results


def save_examples():
    """A figure with two examples per generator in every view (for the paper)."""
    rng = np.random.default_rng(0)
    picks = [i for g in GEN_ORDER for i in rng.choice(np.where(GEN == g)[0], 2, replace=False)]
    cols = ["orig", "binary", "stroke", "bgonly", "orig@printscan", "stroke@printscan"]
    canvas = Image.new("L", (S * len(cols), (S + 14) * len(picks) + 14), 255)
    d = ImageDraw.Draw(canvas)
    for c, v in enumerate(cols):
        d.text((c * S + 4, 1), v, fill=0)
    for r, i in enumerate(picks):
        d.text((2, 14 + r * (S + 14)), GEN[i], fill=0)
        for c, v in enumerate(cols):
            canvas.paste(Image.fromarray(VIEWS[v][i]), (c * S, 28 + r * (S + 14)))
    canvas.save(OUT_DIR / "fig_views_examples.png")


if want("examples"):
    save_examples()

# %% [markdown]
# ## Shared helpers: splits, metrics, prediction store

# %%
def split_indices(fold, protocol, seed_val):
    """Train/val/test indices. protocol is 'ID' or 'LOGO:<generator>'."""
    test = np.where(FOLD == fold)[0]
    trv = np.where(FOLD != fold)[0]
    if protocol.startswith("LOGO:"):
        held = protocol.split(":")[1]
        test = test[np.isin(GEN[test], ["Human", held])]
        trv = trv[GEN[trv] != held]
    gcode = pd.Series(GEN[trv]).map({g: i for i, g in enumerate(GEN_ORDER)}).values
    sg = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed_val)
    tr_i, va_i = next(sg.split(trv, gcode, meta.group.values[trv]))
    return trv[tr_i], trv[va_i], test


def auc_fast(y, p):
    y = np.asarray(y)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def metrics(y, p, thr=0.5):
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    ai_r = tp / (tp + fn) if tp + fn else np.nan
    hu_r = tn / (tn + fp) if tn + fp else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return dict(n=len(y), n_ai=int(y.sum()), auc=auc_fast(y, p), acc=(tp + tn) / len(y),
                bal_acc=np.nanmean([ai_r, hu_r]), f1=f1, precision=prec, ai_recall=ai_r, human_recall=hu_r)


PRED_CSV = OUT_DIR / "predictions.csv"   # one row per (run, image, condition)
RUNS_CSV = OUT_DIR / "runs.jsonl"        # one JSON line per trained/evaluated run


def done_runs():
    if not RUNS_CSV.exists():
        return set()
    return set(read_runs().run_id)


def read_runs():
    return pd.read_json(RUNS_CSV, lines=True)


def store(run_info, idx, probs, cond="clean"):
    df = pd.DataFrame(dict(run_id=run_info["run_id"], idx=idx, cond=cond, prob=np.round(probs, 5)))
    df.to_csv(PRED_CSV, mode="a", header=not PRED_CSV.exists(), index=False)


def log_run(run_info):
    clean = {k: (v.item() if hasattr(v, "item") else v) for k, v in run_info.items()}
    with open(RUNS_CSV, "a") as fh:
        fh.write(json.dumps(clean, default=str) + "\n")


def time_left():
    return CFG["max_hours"] - (time.time() - T0) / 3600


# %% [markdown]
# ## 3. Shortcut probe
#
# If ten global image statistics (no deep learning) separate the classes, the
# dataset contains acquisition shortcuts and a CNN's accuracy on it says little
# about AI-generation detection. The probe is run on the raw images and on
# each preprocessed view, with the same folds and protocols as the CNNs.

# %%
def run_probe():
    done = done_runs()
    for source in ["raw", "orig", "binary", "stroke"]:
        X_all = (FEATS[FEATS.source == source].sort_values("idx").drop(columns=["idx", "source"])
                 .dropna(axis=1, how="all").fillna(0).values)
        for protocol in ["ID"] + [f"LOGO:{g}" for g in AI_GENS]:
            for clf_name in ["probe_lr", "probe_hgb"]:
                for fold in range(CFG["n_folds"]):
                    rid = f"{clf_name}|{source}|{protocol}|f{fold}|s0"
                    if rid in done:
                        continue
                    tr, va, te = split_indices(fold, protocol, CFG["fold_seed"] + fold)
                    tr = np.concatenate([tr, va])
                    if clf_name == "probe_lr":
                        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced"))
                    else:
                        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, class_weight="balanced",
                                                             random_state=0)
                    clf.fit(X_all[tr], Y[tr])
                    p = clf.predict_proba(X_all[te])[:, 1]
                    info = dict(run_id=rid, method=clf_name, view=source, protocol=protocol, fold=fold, seed=0,
                                **{"test_" + k: v for k, v in metrics(Y[te], p).items() if k in ("auc", "bal_acc")})
                    store(info, te, p)
                    log_run(info)
    print("probe done")


if want("probe"):
    run_probe()

# %% [markdown]
# ## 4. CNNs: one protocol for all five architectures
#
# Images live on the GPU as uint8; augmentation (rotation +-5 deg, translation
# +-3 %, scale 0.97-1.03, brightness/contrast +-10 %) is done per sample on the
# GPU. Pretrained models: 3 head-only epochs (lr 1e-3), then full fine-tuning
# (lr 1e-4). Custom CNN: lr 1e-3 throughout. AdamW, class-weighted CE,
# ReduceLROnPlateau(0.5, 2), early stopping on validation loss (patience 6),
# best-validation-loss weights are used for testing.

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
torch.backends.cudnn.benchmark = True
print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "")

IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class CustomCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers, c_in = [], 3
        for c in (32, 64, 128, 256):
            layers += [nn.Conv2d(c_in, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, 64),
                                        nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(64, 2))

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(name):
    W = torchvision.models
    if name == "custom_cnn":
        return CustomCNN(), None
    if name == "resnet18":
        m = W.resnet18(weights=W.ResNet18_Weights.IMAGENET1K_V1); m.fc = nn.Linear(m.fc.in_features, 2); head = m.fc
    elif name == "efficientnet_b0":
        m = W.efficientnet_b0(weights=W.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2); head = m.classifier
    elif name == "mobilenet_v2":
        m = W.mobilenet_v2(weights=W.MobileNet_V2_Weights.IMAGENET1K_V1)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2); head = m.classifier
    elif name == "densenet121":
        m = W.densenet121(weights=W.DenseNet121_Weights.IMAGENET1K_V1)
        m.classifier = nn.Linear(m.classifier.in_features, 2); head = m.classifier
    else:
        raise ValueError(name)
    return m, head


def gpu_augment(x):
    """x: B,1,H,W in [0,1] (1 = white). Per-sample affine + brightness/contrast."""
    B = x.shape[0]
    dev = x.device
    ang = (torch.rand(B, device=dev) * 2 - 1) * math.radians(5)
    sc = 1 + (torch.rand(B, device=dev) * 2 - 1) * 0.03
    tx, ty = [(torch.rand(B, device=dev) * 2 - 1) * 0.06 for _ in range(2)]
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = 1 - F.grid_sample(1 - x, grid, padding_mode="zeros", align_corners=False)
    b = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.1
    c = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.1
    m = x.mean((2, 3), keepdim=True)
    return ((x - m) * c + m).mul(b).clamp(0, 1)


class Normaliser:
    def __init__(self, model_name, train_imgs_u8):
        if model_name == "custom_cnn":
            v = train_imgs_u8.float() / 255
            self.mean, self.std = [float(v.mean())] * 3, [float(v.std())] * 3
        else:
            self.mean, self.std = IMNET_MEAN, IMNET_STD
        self.m = torch.tensor(self.mean, device=DEVICE).view(1, 3, 1, 1)
        self.s = torch.tensor(self.std, device=DEVICE).view(1, 3, 1, 1)

    def __call__(self, x1):
        return (x1.expand(-1, 3, -1, -1) - self.m) / self.s


def batches(n, bs, shuffle, gen=None):
    order = torch.randperm(n, generator=gen) if shuffle else torch.arange(n)
    for k in range(0, n, bs):
        yield order[k:k + bs]


@torch.no_grad()
def predict(model, imgs_u8, norm, bs=128):
    model.eval()
    out = []
    for b in batches(len(imgs_u8), bs, False):
        x = imgs_u8[b.to(imgs_u8.device)].to(DEVICE, non_blocking=True).float().unsqueeze(1) / 255
        with torch.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
            logits = model(norm(x))
        out.append(torch.softmax(logits.float(), 1)[:, 1].cpu())
    return torch.cat(out).numpy()


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def train_one(model_name, view, tr, va, seed):
    set_seed(seed)
    X = torch.from_numpy(VIEWS[view]).to(DEVICE)
    model, head = build_model(model_name)
    model = model.to(DEVICE)
    norm = Normaliser(model_name, X[torch.from_numpy(tr).to(DEVICE)])
    counts = np.bincount(Y[tr], minlength=2)
    cw = torch.tensor(len(tr) / (2.0 * counts), dtype=torch.float32, device=DEVICE)
    crit = nn.CrossEntropyLoss(weight=cw)
    Yt = torch.from_numpy(Y).to(DEVICE)
    tr_t, va_t = torch.from_numpy(tr).to(DEVICE), torch.from_numpy(va).to(DEVICE)

    def make_opt(params, lr):
        o = torch.optim.AdamW(params, lr=lr, weight_decay=CFG["weight_decay"])
        return o, torch.optim.lr_scheduler.ReduceLROnPlateau(o, mode="min", factor=0.5, patience=2)

    if head is not None:
        for p in model.parameters():
            p.requires_grad = False
        for p in head.parameters():
            p.requires_grad = True
        opt, sched = make_opt(head.parameters(), CFG["lr_head"])
    else:
        opt, sched = make_opt(model.parameters(), CFG["lr_custom"])
    scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)
    g = torch.Generator().manual_seed(seed)

    best, best_state, best_ep, bad = float("inf"), None, 0, 0
    for ep in range(1, CFG["max_epochs"] + 1):
        if head is not None and ep == CFG["warmup_epochs"] + 1:
            for p in model.parameters():
                p.requires_grad = True
            opt, sched = make_opt(model.parameters(), CFG["lr_finetune"])
        model.train()
        for b in batches(len(tr), CFG["batch_size"], True, g):
            idx = tr_t[b.to(DEVICE)]
            x = gpu_augment(X[idx].float().unsqueeze(1) / 255)
            with torch.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
                loss = crit(model(norm(x)), Yt[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        model.eval()
        vl, n = 0.0, 0
        with torch.no_grad():
            for b in batches(len(va), 128, False):
                idx = va_t[b.to(DEVICE)]
                x = X[idx].float().unsqueeze(1) / 255
                with torch.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
                    vl += float(crit(model(norm(x)).float(), Yt[idx])) * len(idx)
                n += len(idx)
        vl /= n
        sched.step(vl)
        if vl < best - 1e-4:
            best, best_ep, bad = vl, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= CFG["patience"]:
                break
    model.load_state_dict(best_state)
    return model, norm, dict(epochs=ep, best_epoch=best_ep, val_loss=round(best, 5))


def cnn_jobs():
    """Ordered so the most important runs finish first if time runs out."""
    J, F_ = [], range(CFG["n_folds"])
    M = CFG["models"]
    protos = ["ID"] + [f"LOGO:{g}" for g in AI_GENS]
    J += [(m, v, "ID", f, 0) for v in CFG["main_views"] for m in M for f in F_]
    J += [(m, v, p, f, 0) for v in CFG["main_views"] for p in protos[1:] for m in M for f in F_]
    J += [(m, v, "ID", f, 0) for v in CFG["extra_views"] for m in M for f in F_]
    J += [(m, "bgonly", "ID", f, 0) for m in M[:2] for f in F_]
    J += [(m, v, p, f, 0) for v in CFG["extra_views"] for p in protos[1:] for m in M[:2] for f in F_]
    J += [(m, v, "ID", f, s) for s in CFG["extra_seeds"] for v in CFG["main_views"] for m in M for f in F_]
    if QUICK:
        J = [j for j in J if j[3] == 0 and j[2] in ("ID", "LOGO:Gemini") and j[1] in ("orig", "stroke", "bgonly")]
    return J


def run_cnns():
    done = done_runs()
    jobs = [j for j in cnn_jobs() if "|".join([j[0], j[1], j[2], f"f{j[3]}", f"s{j[4]}"]) not in done]
    print(f"{len(jobs)} CNN runs to do, {time_left():.1f} h left")
    durations = []
    for k, (m, v, p, f, s) in enumerate(jobs):
        est = np.mean(durations[-10:]) / 3600 if durations else 0.02
        if time_left() < est + 0.4:
            print("stopping: time budget reached; re-run with this output attached to continue")
            break
        t = time.time()
        tr, va, te = split_indices(f, p, CFG["fold_seed"] + f)
        model, norm, tinfo = train_one(m, v, tr, va, seed=s)
        rid = "|".join([m, v, p, f"f{f}", f"s{s}"])
        Xte = torch.from_numpy(VIEWS[v][te])
        prob = predict(model, Xte, norm)
        mt = metrics(Y[te], prob)
        info = dict(run_id=rid, method=m, view=v, protocol=p, fold=f, seed=s, **tinfo,
                    test_auc=mt["auc"], test_bal_acc=mt["bal_acc"], seconds=round(time.time() - t, 1))
        store(info, te, prob)
        if p == "ID" and s == 0 and v in VIEW_FNS:
            for d in CFG["degradations"]:
                store(info, te, predict(model, torch.from_numpy(VIEWS[f"{v}@{d}"][te]), norm), cond=d)
            if CFG["save_ckpt"]:
                torch.save(dict(state={k: x.half() for k, x in model.state_dict().items()},
                                mean=norm.mean, std=norm.std), CKPT_DIR / (rid.replace("|", "__").replace(":", "-") + ".pt"))
        log_run(info)
        durations.append(time.time() - t)
        print(f"[{k + 1}/{len(jobs)}] {rid}: auc={mt['auc']:.3f} bal_acc={mt['bal_acc']:.3f} "
              f"ep={tinfo['epochs']} ({durations[-1]:.0f}s, {time_left():.1f} h left)")
        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()


if want("cnn"):
    run_cnns()

# %% [markdown]
# ## 5. CLIP linear probe (UnivFD-style baseline)
#
# Frozen CLIP image embeddings + logistic regression. This family of detectors
# is reported to generalise better across generators than trained-from-scratch
# CNNs (Ojha et al., CVPR 2023), so it is the natural baseline for LOGO.

# %%
def clip_embeddings(view):
    path = CACHE_DIR / f"clip_{CFG['clip_model'].replace('/', '_')}_{view}.npy"
    if path.exists():
        return np.load(path)
    from transformers import CLIPModel, CLIPImageProcessor
    model = CLIPModel.from_pretrained(CFG["clip_model"]).to(DEVICE).eval()
    proc = CLIPImageProcessor.from_pretrained(CFG["clip_model"])
    feats = []
    with torch.no_grad():
        for k in range(0, N, 64):
            ims = [Image.fromarray(a).convert("RGB") for a in VIEWS[view][k:k + 64]]
            px = proc(images=ims, return_tensors="pt")["pixel_values"].to(DEVICE)
            e = model.get_image_features(pixel_values=px)
            if not torch.is_tensor(e):                      # newer transformers return an output object
                e = e.pooler_output if getattr(e, "pooler_output", None) is not None else e[0]
            feats.append(F.normalize(e.float(), dim=-1).cpu().numpy())
    E = np.concatenate(feats)
    np.save(path, E)
    del model
    return E


def run_clip():
    done = done_runs()
    for view in ["orig", "binary", "stroke"]:
        try:
            E = clip_embeddings(view)
        except Exception as e:
            print("CLIP failed:", e)
            return
        for protocol in ["ID"] + [f"LOGO:{g}" for g in AI_GENS]:
            for fold in range(CFG["n_folds"]):
                rid = f"clip_lp|{view}|{protocol}|f{fold}|s0"
                if rid in done:
                    continue
                tr, va, te = split_indices(fold, protocol, CFG["fold_seed"] + fold)
                tr = np.concatenate([tr, va])
                clf = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced").fit(E[tr], Y[tr])
                p = clf.predict_proba(E[te])[:, 1]
                info = dict(run_id=rid, method="clip_lp", view=view, protocol=protocol, fold=fold, seed=0,
                            test_auc=auc_fast(Y[te], p))
                store(info, te, p)
                log_run(info)
    print("CLIP probe done")


if want("clip"):
    run_clip()

# %% [markdown]
# ## 6. External zero-shot detectors on the same images
#
# Every image gets exactly one out-of-fold prediction from our models, so
# running the public detectors on all images gives a comparison on identical
# data. Each detector sees the raw file (as a user would upload it) and the
# preprocessed `orig` view.

# %%
HUMAN_WORDS = {"real", "human", "natural", "authentic", "not_ai", "nature"}
AI_WORDS = ("ai", "artificial", "fake", "generated", "synthetic", "sdxl", "diffusion")


def ai_label_ids(id2label):
    ids = []
    for i, lab in id2label.items():
        l = lab.lower().strip()
        if l in HUMAN_WORDS:
            continue
        if any(w in l for w in AI_WORDS):
            ids.append(int(i))
    return ids


def run_external(paths=None, tag="ext", extra_rows=None):
    """paths: optional list of image paths (physical set). Default: the whole dataset."""
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    done = done_runs()
    for name in CFG["external_detectors"]:
        sources = ["raw", "orig"] if paths is None else ["raw"]
        todo = [s for s in sources if f"{tag}:{name}|{s}|zero_shot|all|s0" not in done]
        if not todo:
            continue
        try:
            proc = AutoImageProcessor.from_pretrained(name)
            model = AutoModelForImageClassification.from_pretrained(name).to(DEVICE).eval()
        except Exception as e:
            print(f"skip {name}: {e}")
            continue
        ids = ai_label_ids(model.config.id2label)
        print(name, model.config.id2label, "-> AI ids", ids)
        if not ids:
            continue
        for s in todo:
            probs = []
            with torch.no_grad():
                for k in range(0, N if paths is None else len(paths), 32):
                    if s == "raw":
                        lst = (meta.rel.iloc[k:k + 32].map(lambda r: DATA_ROOT / r) if paths is None else paths[k:k + 32])
                        ims = [Image.open(p).convert("RGB") for p in lst]
                    else:
                        ims = [Image.fromarray(a).convert("RGB") for a in VIEWS["orig"][k:k + 32]]
                    inp = {kk: vv.to(DEVICE) for kk, vv in proc(images=ims, return_tensors="pt").items()}
                    pr = torch.softmax(model(**inp).logits.float(), -1)[:, ids].sum(1)
                    probs.append(pr.cpu().numpy())
            p = np.concatenate(probs)
            idx = np.arange(len(p))
            rid = f"{tag}:{name}|{s}|zero_shot|all|s0"
            info = dict(run_id=rid, method=f"{tag}:{name}", view=s, protocol="zero_shot", fold=-1, seed=0)
            if paths is None:
                info["test_auc"] = auc_fast(Y, p)
            store(info, idx, p)
            log_run(info)
        del model
    print("external detectors done")


if want("external"):
    run_external()

# %% [markdown]
# ## 7. Grad-CAM: where do the models look?
#
# For every test image of the fold-wise ID models (custom CNN and ResNet18,
# orig and stroke views) we measure the share of Grad-CAM mass that falls on
# the ink (dilated 3 px) and on the white padding outside the signature box,
# each divided by the share of the image that region covers (1.0 = no
# preference).

# %%
def gradcam_stats():
    out_csv = OUT_DIR / "gradcam_stats.csv"
    if out_csv.exists():
        return
    rows = []
    for m in ["custom_cnn", "resnet18"]:
        for v in ["orig", "stroke"]:
            for f in range(CFG["n_folds"]):
                ck = CKPT_DIR / f"{m}__{v}__ID__f{f}__s0.pt"
                if not ck.exists():
                    continue
                model, _ = build_model(m)
                blob = torch.load(ck, map_location="cpu")
                model.load_state_dict({k: x.float() for k, x in blob["state"].items()})
                model = model.to(DEVICE).eval()
                norm = Normaliser.__new__(Normaliser)
                norm.mean, norm.std = blob["mean"], blob["std"]
                norm.m = torch.tensor(norm.mean, device=DEVICE).view(1, 3, 1, 1)
                norm.s = torch.tensor(norm.std, device=DEVICE).view(1, 3, 1, 1)
                layer = model.features[-4] if m == "custom_cnn" else model.layer4[-1]
                store_ = {}
                h1 = layer.register_forward_hook(lambda mod, i, o: store_.__setitem__("a", o))
                te = np.where(FOLD == f)[0]
                for b in batches(len(te), 32, False):
                    ii = te[b.numpy()]
                    x = torch.from_numpy(VIEWS[v][ii]).to(DEVICE).float().unsqueeze(1) / 255
                    model.zero_grad()
                    logits = model(norm(x))
                    a = store_["a"]
                    pred = logits.argmax(1)                    # explain the predicted class
                    grad = torch.autograd.grad(logits.gather(1, pred[:, None]).sum(), a)[0]
                    cam = F.relu((grad.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
                    cam = F.interpolate(cam, size=(S, S), mode="bilinear", align_corners=False)[:, 0]
                    cam = cam.detach().cpu().numpy()
                    for j, i in enumerate(ii):
                        img = VIEWS[v][i]
                        ink = cv2.dilate((img < 128).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
                        ys, xs = np.nonzero(img < 200)
                        box = np.zeros_like(ink)
                        if len(ys):
                            box[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
                        c = cam[j]
                        tot = c.sum()
                        ok = tot > 1e-8
                        rows.append(dict(method=m, view=v, fold=f, idx=int(i), generator=GEN[i], pred=int(pred[j]),
                                         ink_ratio=float((c[ink].sum() / tot) / max(ink.mean(), 1e-6)) if ok else np.nan,
                                         pad_ratio=float((c[~box].sum() / tot) / max((~box).mean(), 1e-6)) if ok else np.nan))
                h1.remove()
                if f == 0:
                    save_cam_figure(model, norm, layer, m, v, te)
                del model
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print("Grad-CAM stats saved")


def save_cam_figure(model, norm, layer, m, v, te):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(1)
    picks = [rng.choice(te[GEN[te] == g]) for g in GEN_ORDER if (GEN[te] == g).any()]
    fig, ax = plt.subplots(1, len(picks), figsize=(3 * len(picks), 3))
    st = {}
    h = layer.register_forward_hook(lambda mod, i, o: st.__setitem__("a", o))
    for k, i in enumerate(picks):
        x = torch.from_numpy(VIEWS[v][i:i + 1]).to(DEVICE).float().unsqueeze(1) / 255
        logits = model(norm(x))
        grad = torch.autograd.grad(logits[0, int(logits.argmax(1))], st["a"])[0]
        cam = F.relu((grad.mean((2, 3), keepdim=True) * st["a"]).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(S, S), mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        ax[k].imshow(VIEWS[v][i], cmap="gray"); ax[k].imshow(cam, cmap="jet", alpha=0.4)
        ax[k].set_title(f"{GEN[i]}  p(AI)={torch.softmax(logits, 1)[0, 1]:.2f}", fontsize=9); ax[k].axis("off")
    h.remove()
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"fig_gradcam_{m}_{v}.png", dpi=150)
    plt.close(fig)


if want("gradcam"):
    gradcam_stats()

# %% [markdown]
# ## 8. Optional: physical test set
#
# Put a folder named `physical` (anywhere under /kaggle/input) containing the
# images and `physical_metadata.csv` with columns
# `file,label,generator,capture,subject,source_rel`:
#
# * `label` 0 = genuine handwriting, 1 = printed AI signature
# * `capture` scan or phone
# * `subject` volunteer ID for genuine signatures (any string for AI)
# * `source_rel` for printed AI images, the path inside the dataset
#   (e.g. `AI/gemini/12/image_05.jpeg`), so the fold model that never saw it
#   is used; leave empty for new genuine signatures (5-fold ensemble is used).

# %%
def run_physical():
    csv = find_file("physical_metadata.csv")
    if csv is None:
        print("no physical test set found (optional)")
        return
    pdir = csv.parent
    pm = pd.read_csv(csv, keep_default_na=False)
    rel2idx = dict(zip(meta.rel, range(N)))
    rows = []
    imgs = {v: [] for v in VIEW_FNS}
    for r in pm.itertuples():
        gray = rgb_to_l(load_rgb(pdir / r.file))
        for v, fn in VIEW_FNS.items():
            imgs[v].append(fn(gray))
    for v in imgs:
        imgs[v] = np.stack(imgs[v])
    src_fold = np.array([FOLD[rel2idx[s]] if s in rel2idx else -1 for s in pm.source_rel])
    for m in CFG["models"]:
        for v in VIEW_FNS:
            probs = np.zeros((CFG["n_folds"], len(pm)))
            ok = True
            for f in range(CFG["n_folds"]):
                ck = CKPT_DIR / f"{m}__{v}__ID__f{f}__s0.pt"
                if not ck.exists():
                    ok = False
                    break
                model, _ = build_model(m)
                blob = torch.load(ck, map_location="cpu")
                model.load_state_dict({k: x.float() for k, x in blob["state"].items()})
                model = model.to(DEVICE)
                norm = Normaliser.__new__(Normaliser)
                norm.mean, norm.std = blob["mean"], blob["std"]
                norm.m = torch.tensor(norm.mean, device=DEVICE).view(1, 3, 1, 1)
                norm.s = torch.tensor(norm.std, device=DEVICE).view(1, 3, 1, 1)
                probs[f] = predict(model, torch.from_numpy(imgs[v]), norm)
            if not ok:
                continue
            p = np.where(src_fold >= 0, probs[np.clip(src_fold, 0, None), np.arange(len(pm))], probs.mean(0))
            for j, r in enumerate(pm.itertuples()):
                rows.append(dict(method=m, view=v, file=r.file, label=int(r.label), generator=r.generator,
                                 capture=r.capture, subject=r.subject, prob=float(p[j])))
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "physical_predictions.csv", index=False)
    summ = []
    for (m, v, cap), d in out.groupby(["method", "view", "capture"]):
        summ.append(dict(method=m, view=v, capture=cap, **metrics(d.label.values, d.prob.values)))
    pd.DataFrame(summ).to_csv(OUT_DIR / "physical_summary.csv", index=False)
    print(pd.DataFrame(summ).round(3).to_string())


if want("physical"):
    run_physical()

# %% [markdown]
# ## 9. Summary tables
#
# For every method / view / protocol: metrics on the pooled out-of-fold
# predictions with 95 % cluster-bootstrap CIs (resampling writers / GPT names),
# plus mean and SD over the fold (x seed) runs.

# %%
def cluster_boot(y, p, groups, fns, B, seed=0):
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(ug))]
    stats = {k: [] for k in fns}
    for _ in range(B):
        ii = np.concatenate([members[k] for k in rng.integers(0, len(ug), len(ug))])
        for k, fn in fns.items():
            stats[k].append(fn(y[ii], p[ii]))
    return {k: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)) for k, v in stats.items()}


BOOT_FNS = {
    "auc": auc_fast,
    "bal_acc": lambda y, p: metrics(y, p)["bal_acc"],
    "ai_recall": lambda y, p: ((p >= .5) & (y == 1)).sum() / max(1, (y == 1).sum()),
    "human_recall": lambda y, p: ((p < .5) & (y == 0)).sum() / max(1, (y == 0).sum()),
}


def md(df, index=True):
    try:
        return df.to_markdown(index=index)
    except ImportError:                       # tabulate not installed
        return "```\n" + df.to_string(index=index) + "\n```"


def summarise():
    runs = read_runs()
    preds = pd.read_csv(PRED_CSV)
    preds = preds.merge(runs[["run_id", "method", "view", "protocol", "fold", "seed"]], on="run_id")
    preds["y"] = Y[preds.idx.values]
    preds["gen"] = GEN[preds.idx.values]
    preds["group"] = meta.group.values[preds.idx.values]
    preds["dfold"] = FOLD[preds.idx.values]
    rows = []
    keys = ["method", "view", "protocol", "seed", "cond"]
    for key, d in preds.groupby(keys):
        subsets = {"all": d}
        if key[2] in ("ID", "zero_shot"):
            for g in AI_GENS:
                subsets[g] = d[d.gen.isin(["Human", g])]
        else:
            subsets[key[2].split(":")[1]] = d
        for sub, ds in subsets.items():
            y, p = ds.y.values, ds.prob.values
            pooled = metrics(y, p)
            ci = cluster_boot(y, p, ds.group.values, BOOT_FNS, CFG["n_boot"])
            per_fold = [metrics(x.y.values, x.prob.values) for _, x in ds.groupby("dfold")]
            r = dict(zip(keys, key), subset=sub, **pooled)
            for k, (lo, hi) in ci.items():
                r[k + "_lo"], r[k + "_hi"] = lo, hi
            for k in ("auc", "bal_acc", "ai_recall", "human_recall"):
                vals = [pf[k] for pf in per_fold]
                r[k + "_fold_mean"], r[k + "_fold_sd"] = np.nanmean(vals), np.nanstd(vals)
            rows.append(r)
    S_ = pd.DataFrame(rows)
    S_.to_csv(OUT_DIR / "summary_all.csv", index=False)

    # multi-seed variability for the CNNs (mean/SD over fold x seed runs)
    rr = runs[runs.protocol == "ID"].groupby(["method", "view"]).agg(
        runs=("run_id", "count"), seeds=("seed", "nunique"),
        auc_mean=("test_auc", "mean"), auc_sd=("test_auc", "std"),
        bal_acc_mean=("test_bal_acc", "mean"), bal_acc_sd=("test_bal_acc", "std")).reset_index()
    rr.to_csv(OUT_DIR / "summary_seed_variability.csv", index=False)

    def fmt(r, k):
        return f"{r[k]:.3f} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}]"

    lines = ["# Results summary", "", f"GPT grouping: **{gpt_grouping}**", ""]
    seed0 = S_[(S_.seed == 0) & (S_.cond == "clean")]
    lines += ["## 1. In-distribution (5-fold, all generators), pooled OOF, 95% cluster-bootstrap CI", "",
              "| method | view | AUC | bal. acc | AI recall | human recall | AUC fold mean±sd |", "|---|---|---|---|---|---|---|"]
    for _, r in seed0[(seed0.protocol.isin(["ID", "zero_shot"])) & (seed0.subset == "all")].sort_values(["view", "method"]).iterrows():
        lines.append(f"| {r.method} | {r['view']} | {fmt(r, 'auc')} | {fmt(r, 'bal_acc')} | {fmt(r, 'ai_recall')} | "
                     f"{fmt(r, 'human_recall')} | {r.auc_fold_mean:.3f}±{r.auc_fold_sd:.3f} |")
    lines += ["", "## 2. Per generator (Human + one generator)", "",
              "| method | view | protocol | generator | AUC | AI recall | human recall |", "|---|---|---|---|---|---|---|"]
    for _, r in seed0[seed0.subset.isin(AI_GENS)].sort_values(["view", "method", "subset", "protocol"]).iterrows():
        lines.append(f"| {r.method} | {r['view']} | {r.protocol} | {r.subset} | {fmt(r, 'auc')} | "
                     f"{fmt(r, 'ai_recall')} | {fmt(r, 'human_recall')} |")
    deg = S_[(S_.seed == 0) & (S_.protocol == "ID") & (S_.subset == "all")]
    if (deg.cond != "clean").any():
        piv = deg.pivot_table(index=["method", "view"], columns="cond", values="auc").round(3)
        piv = piv[piv.drop(columns="clean").notna().any(axis=1)]
        lines += ["", "## 3. Robustness: AUC under symmetric degradations (ID models)", "", md(piv)]
    lines += ["", "## 4. Seed variability (ID, per-run test AUC)", "", md(rr.round(4), index=False)]
    if (OUT_DIR / "gradcam_stats.csv").exists():
        gc = pd.read_csv(OUT_DIR / "gradcam_stats.csv").groupby(["method", "view", "generator"])[
            ["ink_ratio", "pad_ratio"]].mean().round(3)
        lines += ["", "## 5. Grad-CAM attention (ratio > 1 = more attention than area share)", "", md(gc)]
    (OUT_DIR / "RESULTS.md").write_text("\n".join(lines))
    print("\n".join(lines[:60]))


if want("summary"):
    summarise()

# zip everything except checkpoints and image caches for download
if want("summary"):
  with zipfile.ZipFile(OUT_DIR.parent / "results_for_paper.zip" if ON_KAGGLE else OUT_DIR / "results_for_paper.zip", "w",
                       zipfile.ZIP_DEFLATED) as z:
      for p in OUT_DIR.rglob("*"):
          if p.is_file() and "ckpt" not in p.parts and "cache" not in p.parts and p.suffix != ".zip":
              z.write(p, p.relative_to(OUT_DIR))
print(f"finished in {(time.time() - T0) / 3600:.2f} h")
