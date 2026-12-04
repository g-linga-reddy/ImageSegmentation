"""Plain-Python export of Linga-shallow-skips.ipynb: the code cells in notebook order.

Run it from a folder that holds the dataset archive, exactly as the notebook is run.
"""

# %%
import hashlib
import importlib.metadata
import io
import json
import math
import platform
import random
import shutil
import subprocess
import sys
import time
import zipfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from IPython.display import display
from matplotlib.patches import Patch
from PIL import Image, ImageEnhance, ImageOps

try:
    from pycocotools import mask as coco_mask
except ImportError:
    # pycocotools is the one package a fresh runtime may lack
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pycocotools"], check=True)
    from pycocotools import mask as coco_mask

# %%
START_CLEAN = True          # False keeps earlier outputs so an interrupted session can continue

CFG = SimpleNamespace(
    # data and split
    split_fractions={"train": 0.70, "val": 0.15, "test": 0.15},
    split_seed=9, split_tries=200,      # candidate splits searched for the best clock balance
    min_clock_images=7,                 # floor for clock-positive images in validation and in test
    phash_max=8,                        # Hamming distance (of 64 bits) treated as a near copy
    # input
    canvas=320,                         # square network input, a multiple of the encoder stride 32
    scale_range=(1.0, 1.4),             # resize to canvas * s, then crop a canvas window
    jitter_range=(0.8, 1.2),            # brightness, contrast and saturation factors
    anchor_crop_prob=0.5,               # share of crops placed on a pixel of the rarest class in the image
    rare_image_boost=3.0,               # how much more often an image with the rarest class is drawn
    # network and arms
    skip_strides=(1, 2, 4, 8, 16),
    decoder_widths=(256, 128, 64, 32, 32),
    arms={"full": (), "no_s1s2": (1, 2), "no_s1s2s4": (1, 2, 4)},   # skip strides fed as zeros
    # optimisation
    epochs=45, batch=8,
    lr_options={"split": (0.002, 0.02), "single": (0.01, 0.01)},    # (encoder, decoder) candidates for the pilot
    momentum=0.9, weight_decay=1e-4, poly_power=0.9,
    enet_c=1.02,                        # constant of the ENet class weighting
    seeds=(901, 902, 903),
    pilot_seed=900, pilot_epochs=6, timing_steps=6,
    state_every=5,                      # longest stretch of epochs without a resume snapshot
    session_minutes=150,                # time budget the projection is compared with
    # evaluation
    thin_radii=(4, 2),                  # opening radius at the canvas: primary, then the sensitivity check
    boot_reps=3000, boot_seed=909, boot_ci=95,
    gallery_rows=(4, 2),                # images where the full model gains most, and loses most
)

T0 = time.time()
ON_COLAB = "google.colab" in sys.modules
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
WORKERS = 2 if USE_AMP else 0

OUT, CKPT, EVIDENCE_ZIP = Path("linga_out"), Path("linga_checkpoints"), Path("linga_evidence.zip")
if START_CLEAN:
    for old in (OUT, CKPT):
        shutil.rmtree(old, ignore_errors=True)
    EVIDENCE_ZIP.unlink(missing_ok=True)
FIGS = OUT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)
CKPT.mkdir(exist_ok=True)

CFG_TEXT = json.dumps(vars(CFG), sort_keys=True)
CFG_HASH = hashlib.sha256(CFG_TEXT.encode()).hexdigest()[:16]
print(f"start clean: {START_CLEAN} | device: {DEVICE.type} | mixed precision: {USE_AMP} | config hash: {CFG_HASH}")

# %%
NAMES = ["background", "person", "car", "chair", "clock"]
N_CLASSES = len(NAMES)
FOREGROUND = list(range(1, N_CLASSES))
CLOCK = NAMES.index("clock")
CORE = [k for k in FOREGROUND if k != CLOCK]          # person, car, chair: the classes with enough support
ARMS = list(CFG.arms)
BASE_ARM, DEEPEST_ARM = ARMS[0], ARMS[-1]
THIN_R, THIN_R2 = CFG.thin_radii

# Paul Tol's muted scheme, which stays readable with colour-vision deficiency; background in pale grey
PALETTE = np.array([[221, 221, 221], [204, 102, 119], [51, 34, 136], [221, 204, 119], [17, 119, 51]], np.uint8)
LEGEND = [Patch(facecolor=PALETTE[k] / 255, edgecolor="k", label=f"{k} {NAMES[k]}") for k in range(N_CLASSES)]
ARM_COLOUR = dict(zip(ARMS, ("#332288", "#CC6677", "#DDAA33")))
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({"figure.dpi": 100, "axes.titlesize": 10, "axes.labelsize": 9})


def _numpy_to_python(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"cannot store {type(obj).__name__} as JSON")


def write_json(name, obj):
    """Save strict JSON under the evidence folder. Undefined scores (NaN) are stored as null."""
    loose = json.dumps(obj, default=_numpy_to_python)
    strict = json.loads(loose, parse_constant=lambda _: None)
    target = OUT / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(strict, indent=2, allow_nan=False))


def save_figure(fig, name, dpi=110):
    fig.savefig(FIGS / name, dpi=dpi, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def overlay(rgb, labels, alpha=0.6):
    """Blend the class colours over the foreground pixels of an RGB image."""
    out = rgb.astype(np.float32)
    on = labels > 0
    out[on] = (1 - alpha) * out[on] + alpha * PALETTE[labels[on]]
    return out.astype(np.uint8)


ENVIRONMENT = {
    "python": platform.python_version(),
    **{pkg: importlib.metadata.version(pkg) for pkg in
       ("torch", "torchvision", "numpy", "pandas", "matplotlib", "pillow", "pycocotools")},
    "device": DEVICE.type,
    "gpu": torch.cuda.get_device_name(0) if USE_AMP else "none",
    "colab": ON_COLAB,
}
write_json("environment.json", ENVIRONMENT)
write_json("config.json", {"config": vars(CFG), "config_hash": CFG_HASH, "start_clean": START_CLEAN})
pd.Series(ENVIRONMENT, name="value").to_frame()

# %%
ARCHIVE_NAME = "RMDS_segmentation_dataset_semA_2026.zip"


def is_annotation_file(name):
    return Path(name).name == "annotations.json"


def locate_dataset():
    """Return a zip or a folder in the working folder that contains annotations.json, asking Colab for an upload last."""
    for candidate in sorted(Path(".").glob("*.zip")):
        with zipfile.ZipFile(candidate) as zf:
            if any(is_annotation_file(n) for n in zf.namelist()):
                return candidate
    for pattern in ("annotations.json", "*/annotations.json", "*/*/annotations.json"):
        found = [p for p in sorted(Path(".").glob(pattern)) if OUT not in p.parents]
        if found:
            return found[0].parent
    if ON_COLAB:
        from google.colab import files
        print(f"Dataset not found in the working folder. Choose {ARCHIVE_NAME} in the upload dialog.")
        uploaded = files.upload()
        if uploaded:
            return Path(next(iter(uploaded)))
    raise FileNotFoundError(f"Put {ARCHIVE_NAME}, or the extracted folder with annotations.json, in the working folder "
                            "(/content on Colab) and run this cell again.")


def read_dataset(source):
    """Load the annotation dictionary and the bytes of every image it lists."""
    if source.is_dir():
        readers = {p.as_posix(): p.read_bytes for p in source.rglob("*") if p.is_file()}
    else:
        zf = zipfile.ZipFile(source)
        readers = {n: (lambda n=n: zf.read(n)) for n in zf.namelist() if not n.endswith("/")}
    meta = json.loads(readers[min((n for n in readers if is_annotation_file(n)), key=len)]())
    wanted = {r["file_name"] for r in meta["images"]}
    blobs = {Path(n).name: read() for n, read in readers.items() if Path(n).name in wanted}
    missing = sorted(wanted - set(blobs))
    if missing:
        raise FileNotFoundError(f"{len(missing)} images listed in annotations.json are not in the archive, "
                                f"for example {missing[:3]}")
    return meta, blobs


SOURCE = locate_dataset()
META, BLOBS = read_dataset(SOURCE)
IMAGE = {r["id"]: r for r in META["images"]}
ALL_IDS = sorted(IMAGE)
ROW = {iid: n for n, iid in enumerate(ALL_IDS)}
ANNOTATIONS = defaultdict(list)
for ann in META["annotations"]:
    ANNOTATIONS[ann["image_id"]].append(ann)


def load_rgb(iid):
    return np.asarray(Image.open(io.BytesIO(BLOBS[IMAGE[iid]["file_name"]])).convert("RGB"))


print(f"source: {SOURCE.name} | {len(IMAGE)} image records | {len(BLOBS)} image files | "
      f"{len(META['annotations'])} annotations | {len(META['categories'])} categories | "
      f"{len({hashlib.md5(b).hexdigest() for b in BLOBS.values()})} distinct file hashes")

# %%
CATEGORY_NAME = {c["id"]: c["name"] for c in META["categories"]}
CLASS_OF = {cid: (NAMES.index(name) if name in NAMES[1:] else 0) for cid, name in CATEGORY_NAME.items()}
absent_targets = set(NAMES[1:]) - set(CATEGORY_NAME.values())
assert not absent_targets, f"target categories missing from the annotation file: {absent_targets}"


def storage_format(seg):
    if isinstance(seg, dict):
        return "RLE, compressed" if isinstance(seg["counts"], str) else "RLE, uncompressed"
    return "polygon"


def decode_instance(ann, height, width):
    """Boolean mask of one annotation on the image grid."""
    seg = ann["segmentation"]
    if isinstance(seg, dict):
        if list(seg["size"]) != [height, width]:
            raise ValueError(f"annotation {ann['id']} has RLE size {seg['size']} for an image of {[height, width]}")
        rle = ({"size": seg["size"], "counts": seg["counts"].encode("ascii")} if isinstance(seg["counts"], str)
               else coco_mask.frPyObjects(seg, height, width))
    else:
        outlines = [ring for ring in seg if len(ring) >= 6]      # a polygon needs three points
        if not outlines:
            return np.zeros((height, width), bool)
        rle = coco_mask.merge(coco_mask.frPyObjects(outlines, height, width))
    return coco_mask.decode(rle).astype(bool)


LABEL, instance_rows, example_of = {}, [], {}
tally = Counter()
for iid in ALL_IDS:
    height, width = IMAGE[iid]["height"], IMAGE[iid]["width"]
    decoded = []
    for ann in ANNOTATIONS[iid]:
        cls = CLASS_OF[ann["category_id"]]
        if cls:
            decoded.append((ann, cls, decode_instance(ann, height, width)))
    canvas_map = np.zeros((height, width), np.uint8)
    claimed = np.zeros((N_CLASSES, height, width), bool)
    for ann, cls, mask in sorted(decoded, key=lambda d: (-int(d[2].sum()), d[0]["id"])):
        canvas_map[mask] = cls
        claimed[cls] |= mask
        area, fmt = int(mask.sum()), storage_format(ann["segmentation"])
        instance_rows.append({"image": iid, "annotation": ann["id"], "class": NAMES[cls], "format": fmt, "area": area,
                              "side_at_canvas": math.sqrt(area / (height * width)) * CFG.canvas})
        tally["empty decodes"] += area == 0
        tally["crowd annotations"] += int(ann.get("iscrowd", 0))
        tally["polygons with several parts"] += fmt == "polygon" and len(ann["segmentation"]) > 1
        if fmt not in example_of and area > 0.04 * mask.size:
            example_of[fmt] = (iid, ann["id"])
    contested = int((claimed[1:].sum(0) > 1).sum())
    tally["pixels claimed by two classes"] += contested
    tally["images with such pixels"] += contested > 0
    tally["images without foreground"] += not canvas_map.any()
    LABEL[iid] = canvas_map

INSTANCES = pd.DataFrame(instance_rows)
PIXELS = np.stack([np.bincount(LABEL[i].ravel(), minlength=N_CLASSES) for i in ALL_IDS])      # images x classes
assert max(int(m.max()) for m in LABEL.values()) < N_CLASSES
DECODE_CHECKS = {k: int(v) for k, v in tally.items()}
write_json("decoding_checks.json", {
    "category_to_class": {CATEGORY_NAME[c]: NAMES[k] for c, k in sorted(CLASS_OF.items())},
    "target_annotations": len(INSTANCES), **DECODE_CHECKS,
    "foreground_pixel_share_claimed_twice_pct": 100 * DECODE_CHECKS["pixels claimed by two classes"] / PIXELS[:, 1:].sum()})
print(f"{len(INSTANCES)} target annotations |", " | ".join(f"{k}: {v}" for k, v in DECODE_CHECKS.items()),
      f"| share of foreground pixels claimed twice: "
      f"{100 * DECODE_CHECKS['pixels claimed by two classes'] / PIXELS[:, 1:].sum():.2f}%")
pd.crosstab(INSTANCES["format"], INSTANCES["class"]).reindex(columns=NAMES[1:], fill_value=0)

# %%
# One large instance per storage format: the photo, that instance alone, and the finished five-class map.
fig, axes = plt.subplots(len(example_of), 3, figsize=(11, 3.4 * len(example_of)), squeeze=False)
for row, (fmt, (iid, ann_id)) in zip(axes, sorted(example_of.items())):
    rgb = load_rgb(iid)
    ann = next(a for a in ANNOTATIONS[iid] if a["id"] == ann_id)
    alone = decode_instance(ann, *rgb.shape[:2]).astype(np.uint8) * CLASS_OF[ann["category_id"]]
    panels = ((rgb, f"image {iid}"), (overlay(rgb, alone), f"{fmt}: annotation {ann_id}"),
              (overlay(rgb, LABEL[iid]), "five-class map"))
    for ax, (picture, title) in zip(row, panels):
        ax.imshow(picture)
        ax.set_title(title)
        ax.axis("off")
fig.legend(handles=LEGEND, loc="lower center", ncol=N_CLASSES, frameon=False)
fig.tight_layout(rect=(0, 0.04, 1, 1))
save_figure(fig, "decoding-by-format.png")

# %%
def perceptual_hash(rgb, size=32, keep=8):
    grey = np.asarray(Image.fromarray(rgb).convert("L").resize((size, size), Image.LANCZOS), np.float64)
    basis = np.cos(np.pi * (np.arange(size)[None, :] + 0.5) * np.arange(keep)[:, None] / size)    # first DCT-II rows
    low = np.einsum("ij,jk,lk->il", basis, grey, basis).ravel()
    return low > np.median(low[1:])                      # the first coefficient is the mean brightness


HASH_BITS = np.stack([perceptual_hash(load_rgb(i)) for i in ALL_IDS])
distance = (HASH_BITS[:, None, :] != HASH_BITS[None, :, :]).sum(-1)
upper = np.triu_indices(len(ALL_IDS), 1)

parent = list(range(len(ALL_IDS)))


def root(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


for a, b in zip(*upper):
    if distance[a, b] <= CFG.phash_max:
        parent[root(a)] = root(b)
members = defaultdict(list)
for pos, iid in enumerate(ALL_IDS):
    members[root(pos)].append(iid)
GROUPS = sorted(members.values())
DUPLICATE_GROUPS = [g for g in GROUPS if len(g) > 1]

closest = np.argsort(distance[upper], kind="stable")[:6]
fig, axes = plt.subplots(2, len(closest), figsize=(2.5 * len(closest), 4.6))
for col, j in enumerate(closest):
    a, b = upper[0][j], upper[1][j]
    axes[0, col].imshow(load_rgb(ALL_IDS[a]))
    axes[1, col].imshow(load_rgb(ALL_IDS[b]))
    axes[0, col].set_title(f"{ALL_IDS[a]} and {ALL_IDS[b]}\nHamming {distance[a, b]}")
for ax in axes.ravel():
    ax.axis("off")
fig.suptitle("closest image pairs by perceptual hash")
fig.tight_layout()
save_figure(fig, "closest-pairs.png", dpi=90)
print(f"{len(DUPLICATE_GROUPS)} groups of near copies at Hamming <= {CFG.phash_max} "
      f"({sum(map(len, DUPLICATE_GROUPS))} images) | smallest distance found: {distance[upper].min()} | "
      f"{len(GROUPS)} groups to split")

# %%
N_IMAGES = len(ALL_IDS)
QUOTA = {s: int(round(CFG.split_fractions[s] * N_IMAGES)) for s in ("val", "test")}
QUOTA = {"train": N_IMAGES - sum(QUOTA.values()), **QUOTA}
PRESENT = PIXELS[:, 1:] > 0                                             # images x foreground classes
GROUP_PRESENT = np.stack([PRESENT[[ROW[i] for i in g]].any(0) for g in GROUPS])


def stratified_split(seed):
    """Iterative stratification over duplicate groups: place the rarest remaining class first, each group into
    the split that still lacks that class most, without exceeding the image quota of a split."""
    rng = np.random.default_rng(seed)
    waiting = [int(g) for g in rng.permutation(len(GROUPS))]
    lacking = {s: PRESENT.sum(0) * q / N_IMAGES for s, q in QUOTA.items()}
    room = dict(QUOTA)
    parts = {s: [] for s in QUOTA}
    while waiting:
        left = GROUP_PRESENT[waiting].sum(0)
        if left.any():
            rare = int(np.flatnonzero(left)[np.argmin(left[left > 0])])
            batch = [g for g in waiting if GROUP_PRESENT[g, rare]]
        else:
            rare, batch = None, list(waiting)
        for g in batch:
            fits = [s for s in QUOTA if room[s] >= len(GROUPS[g])] or list(QUOTA)
            target = max(fits, key=lambda s: (lacking[s][rare] if rare is not None else 0.0, room[s], rng.random()))
            parts[target] += GROUPS[g]
            room[target] -= len(GROUPS[g])
            lacking[target] = lacking[target] - GROUP_PRESENT[g]
        placed = set(batch)
        waiting = [g for g in waiting if g not in placed]
    return {s: sorted(v) for s, v in parts.items()}


def clock_profile(parts):
    """Clock images, clock pixels and the largest single-image share of clock pixels, per split."""
    profile = {}
    for s, ids in parts.items():
        px = PIXELS[[ROW[i] for i in ids], CLOCK]
        profile[s] = {"images": int((px > 0).sum()), "pixels": int(px.sum()),
                      "largest_image_share": float(px.max() / px.sum()) if px.sum() else float("nan")}
    return profile


candidates = []
for seed in range(CFG.split_seed, CFG.split_seed + CFG.split_tries):
    parts = stratified_split(seed)
    profile = clock_profile(parts)
    sizes_ok = all(len(parts[s]) == q for s, q in QUOTA.items())
    clocks_ok = min(profile["val"]["images"], profile["test"]["images"]) >= CFG.min_clock_images
    if sizes_ok and clocks_ok:
        total = sum(p["pixels"] for p in profile.values())
        imbalance = sum(abs(profile[s]["pixels"] / total - QUOTA[s] / N_IMAGES) for s in QUOTA)
        candidates.append((imbalance, seed, parts))
if not candidates:
    raise RuntimeError(f"none of {CFG.split_tries} candidate splits has {CFG.min_clock_images} clock images in "
                       "validation and in test with exact split sizes")
SPLIT_IMBALANCE, SPLIT_SEED, SPLIT = min(candidates, key=lambda c: c[:2])
TRAIN, VAL, TEST = SPLIT["train"], SPLIT["val"], SPLIT["test"]

assert not (set(TRAIN) & set(VAL)) and not (set(TRAIN) & set(TEST)) and not (set(VAL) & set(TEST)), "splits overlap"
assert sorted(TRAIN + VAL + TEST) == ALL_IDS, "an image is missing from the split"
home = {i: s for s, ids in SPLIT.items() for i in ids}
assert all(len({home[i] for i in g}) == 1 for g in GROUPS), "a duplicate group is divided between splits"

CLOCK_PROFILE = clock_profile(SPLIT)
split_rows = {}
for s, ids in SPLIT.items():
    px = PIXELS[[ROW[i] for i in ids]]
    split_rows[s] = {"images": len(ids),
                     **{f"images with {NAMES[k]}": int((px[:, k] > 0).sum()) for k in FOREGROUND},
                     **{f"pixel share of {NAMES[k]} (%)": round(100 * px[:, k].sum() / px.sum(), 3)
                        for k in range(N_CLASSES)},
                     "clock pixels": CLOCK_PROFILE[s]["pixels"],
                     "share of all clock pixels (%)": round(
                         100 * CLOCK_PROFILE[s]["pixels"] / PIXELS[:, CLOCK].sum(), 1),
                     "largest image share of clock pixels (%)": round(
                         100 * CLOCK_PROFILE[s]["largest_image_share"], 1)}
# one object column per split, so counts stay whole numbers next to the rounded shares
SPLIT_TABLE = pd.DataFrame({s: pd.Series(row, dtype=object) for s, row in split_rows.items()})
SPLIT_TABLE.to_csv(OUT / "split_table.csv")
write_json("split.json", {"split_seed": SPLIT_SEED, "candidates_meeting_the_conditions": len(candidates),
                          "clock_imbalance": SPLIT_IMBALANCE, "train": TRAIN, "val": VAL, "test": TEST,
                          "duplicate_groups": DUPLICATE_GROUPS, "clock_profile": CLOCK_PROFILE})
SPLIT_HASH = hashlib.sha256(json.dumps(SPLIT, sort_keys=True).encode()).hexdigest()[:16]
print(f"{len(candidates)} of {CFG.split_tries} candidate splits met the conditions | chosen seed {SPLIT_SEED} | "
      f"clock imbalance {SPLIT_IMBALANCE:.3f} (0 would be a perfect {'/'.join(str(q) for q in QUOTA.values())} "
      f"spread of clock pixels) | splits are disjoint and cover all {N_IMAGES} images")
SPLIT_TABLE

# %%
train_rows = [ROW[i] for i in TRAIN]
train_pixels = PIXELS[train_rows].sum(0)
PIXEL_SHARE = train_pixels / train_pixels.sum()
ENET_WEIGHT = (1.0 / np.log(CFG.enet_c + PIXEL_SHARE)).astype(np.float32)
RARITY = sorted(FOREGROUND, key=lambda k: PIXEL_SHARE[k])           # foreground classes, rarest first
RAREST = RARITY[0]
together = (PRESENT[train_rows].T.astype(int) @ PRESENT[train_rows].astype(int))
train_instances = INSTANCES[INSTANCES["image"].isin(set(TRAIN)) & (INSTANCES["area"] > 0)]
KEPT_STRIDE = min(s for s in CFG.skip_strides if s not in CFG.arms[DEEPEST_ARM])   # finest skip left in every arm

fig, axes = plt.subplots(1, 3, figsize=(16, 4), gridspec_kw={"width_ratios": [1, 1, 1.1]})
axes[0].barh(NAMES[:0:-1], np.diag(together)[::-1], color=PALETTE[:0:-1] / 255, edgecolor="k")
axes[0].set(title="training images that contain the class", xlabel="number of images", ylabel="class")
axes[1].barh(NAMES[::-1], 100 * PIXEL_SHARE[::-1], color=PALETTE[::-1] / 255, edgecolor="k")
axes[1].set_xscale("log")
axes[1].set(title="share of training pixels", xlabel="percent of pixels (log scale)", ylabel="class")
axes[2].imshow(together, cmap="Purples")
for (r, c), v in np.ndenumerate(together):
    axes[2].text(c, r, v, ha="center", va="center", color="white" if v > together.max() / 2 else "black")
axes[2].set_xticks(range(len(FOREGROUND)), NAMES[1:])
axes[2].set_yticks(range(len(FOREGROUND)), NAMES[1:])
axes[2].grid(False)
axes[2].set(title="training images that contain both classes", xlabel="class", ylabel="class")
fig.tight_layout()
save_figure(fig, "eda-class-balance.png")

CLASS_TABLE = pd.DataFrame({
    "training images": [len(TRAIN)] + list(np.diag(together)),
    "pixel share (%)": 100 * PIXEL_SHARE,
    "background pixels per class pixel": train_pixels[0] / np.maximum(train_pixels, 1),
    "ENet weight": ENET_WEIGHT}, index=NAMES).round(3)
print(f"rarest foreground class by training pixels: {NAMES[RAREST]} | classes from rarest to most common: "
      f"{[NAMES[k] for k in RARITY]}")
CLASS_TABLE

# %%
def to_canvas(labels):
    """Label map on the square network canvas, nearest neighbour so no new label values appear."""
    return np.asarray(Image.fromarray(labels).resize((CFG.canvas, CFG.canvas), Image.NEAREST))


sizes = pd.DataFrame([(IMAGE[i]["width"], IMAGE[i]["height"]) for i in TRAIN], columns=["width", "height"])
sizes["aspect"] = sizes["width"] / sizes["height"]
lost = Counter()
for i in TRAIN:
    small = to_canvas(LABEL[i])
    for k in FOREGROUND:
        lost[NAMES[k]] += bool(PIXELS[ROW[i], k]) and not (small == k).any()

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
axes[0].scatter(sizes["width"], sizes["height"], s=8, alpha=0.4, color="#332288")
axes[0].scatter([CFG.canvas], [CFG.canvas], marker="s", s=70, color="#CC6677", edgecolor="k", label="network canvas")
axes[0].set(title="size of the training images", xlabel="width (px)", ylabel="height (px)")
axes[0].legend()
axes[1].hist(sizes["aspect"], bins=30, color="#DDCC77", edgecolor="k")
axes[1].axvline(1.0, color="k", lw=1, ls="--", label="square canvas")
axes[1].set(title="aspect ratio of the training images", xlabel="width / height", ylabel="number of images")
axes[1].legend()
sides = [train_instances.loc[train_instances["class"] == NAMES[k], "side_at_canvas"].to_numpy() for k in FOREGROUND]
box = axes[2].boxplot(sides, patch_artist=True, showfliers=False)
for patch, k in zip(box["boxes"], FOREGROUND):
    patch.set_facecolor(PALETTE[k] / 255)
axes[2].set_xticks(range(1, len(FOREGROUND) + 1), NAMES[1:])
axes[2].axhline(KEPT_STRIDE, color="k", lw=1, ls="--", label=f"one cell at stride {KEPT_STRIDE}")
axes[2].axhline(CFG.skip_strides[-1] * 2, color="grey", lw=1, ls=":",
                label=f"one cell at the bottleneck (stride {CFG.skip_strides[-1] * 2})")
axes[2].set_yscale("log")
axes[2].set(title="object footprint on the canvas", xlabel="class",
            ylabel="square root of instance area (canvas px, log scale)")
axes[2].legend(fontsize=8)
fig.tight_layout()
save_figure(fig, "eda-sizes-and-footprints.png")

FOOTPRINT_TABLE = pd.DataFrame({
    "instances": [len(s) for s in sides],
    "median side on canvas (px)": [np.median(s) for s in sides],
    f"instances below one stride {KEPT_STRIDE} cell (%)": [100 * np.mean(s < KEPT_STRIDE) for s in sides],
    "instances below one bottleneck cell (%)": [100 * np.mean(s < CFG.skip_strides[-1] * 2) for s in sides],
    "images where the class vanishes on the canvas": [lost[NAMES[k]] for k in FOREGROUND]}, index=NAMES[1:]).round(1)
print(f"training image width: median {sizes['width'].median():.0f} px (range {sizes['width'].min()} to "
      f"{sizes['width'].max()}) | height: median {sizes['height'].median():.0f} px (range {sizes['height'].min()} to "
      f"{sizes['height'].max()}) | aspect ratio: median {sizes['aspect'].median():.2f}, "
      f"{100 * (sizes['aspect'] > 1).mean():.0f}% of images wider than tall | canvas {CFG.canvas} px")
FOOTPRINT_TABLE

# %%
def disc(radius):
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    return torch.from_numpy((yy ** 2 + xx ** 2 <= radius ** 2).astype(np.float32))[None, None]


def thin_parts(mask, radius):
    """Pixels of a boolean mask removed by an opening with a disc. The image frame is not treated as an object
    edge, so a region cut by the frame is not thin for that reason alone."""
    if not mask.any():
        return np.zeros(mask.shape, bool)
    kernel = disc(radius)
    x = torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32))[None, None]
    eroded = F.conv2d(F.pad(x, (radius,) * 4, mode="replicate"), kernel) > kernel.sum() - 0.5
    opened = F.conv2d(eroded.float(), kernel, padding=radius) > 0.5
    return mask & ~opened[0, 0].numpy()


RADII = list(range(1, 2 * max(CFG.thin_radii) + 1))
thin_px = np.zeros((len(RADII), N_CLASSES))
class_px = np.zeros(N_CLASSES)
thin_per_image = {}
for i in TRAIN:
    small = to_canvas(LABEL[i])
    primary = np.zeros(small.shape, bool)
    for k in FOREGROUND:
        region = small == k
        class_px[k] += region.sum()
        for j, r in enumerate(RADII):
            removed = thin_parts(region, r)
            thin_px[j, k] += removed.sum()
            if r == THIN_R:
                primary |= removed
    thin_per_image[i] = primary
THIN_SHARE = thin_px[:, 1:] / class_px[1:]                           # radii x foreground classes
THIN_SHARE_ALL = thin_px[:, 1:].sum(1) / class_px[1:].sum()
THIN_AT_PRIMARY = dict(zip(NAMES[1:], THIN_SHARE[RADII.index(THIN_R)]))

fig, ax = plt.subplots(figsize=(7, 4))
for k in FOREGROUND:
    ax.plot(RADII, 100 * THIN_SHARE[:, k - 1], "o-", color=PALETTE[k] / 255, mec="k", label=NAMES[k])
ax.plot(RADII, 100 * THIN_SHARE_ALL, "k--", label="all foreground")
ax.axvline(THIN_R, color="grey", lw=1.2, label=f"primary radius {THIN_R}")
ax.axvline(THIN_R2, color="grey", lw=0.9, ls=":", label=f"check radius {THIN_R2}")
ax.set(title="thin share of each class on the canvas (training images)", xlabel="opening radius r (canvas px)",
       ylabel="percent of class pixels that are thin")
ax.legend(fontsize=8)
fig.tight_layout()
save_figure(fig, "eda-thin-share.png")

most_thin = sorted(TRAIN, key=lambda i: -int(thin_per_image[i].sum()))[:6]
fig, axes = plt.subplots(1, len(most_thin), figsize=(3 * len(most_thin), 3.4))
for ax, i in zip(axes, most_thin):
    small = to_canvas(LABEL[i])
    view = overlay(np.asarray(Image.fromarray(load_rgb(i)).resize((CFG.canvas, CFG.canvas), Image.BILINEAR)), small)
    view[thin_per_image[i]] = 0
    ax.imshow(view)
    ax.set_title(f"train {i}: {100 * thin_per_image[i].sum() / max((small > 0).sum(), 1):.0f}% of foreground thin")
    ax.axis("off")
fig.suptitle(f"thin pixels at radius {THIN_R} drawn in black")
fig.legend(handles=LEGEND, loc="lower center", ncol=N_CLASSES, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1))
save_figure(fig, "eda-thin-examples.png", dpi=90)

write_json("eda.json", {
    "pixel_share_pct": dict(zip(NAMES, 100 * PIXEL_SHARE)), "enet_weight": dict(zip(NAMES, ENET_WEIGHT)),
    "training_images_with_class": dict(zip(NAMES[1:], np.diag(together))), "co_occurrence": together,
    "image_size_summary": sizes.describe().round(2).to_dict(), "footprints": FOOTPRINT_TABLE.to_dict(),
    "thin_share_by_radius_pct": {r: dict(zip(NAMES[1:], 100 * row)) for r, row in zip(RADII, THIN_SHARE)},
    "thin_share_all_foreground_pct": dict(zip(RADII, 100 * THIN_SHARE_ALL))})
pd.DataFrame({f"thin share at r = {THIN_R} (%)": 100 * THIN_SHARE[RADII.index(THIN_R)],
              f"thin share at r = {THIN_R2} (%)": 100 * THIN_SHARE[RADII.index(THIN_R2)]}, index=NAMES[1:]).round(2)

# %%
REGION_NAMES = ["IoU", "Dice", "precision", "recall"]                 # row order of region_scores
IOU, PRECISION, RECALL = (REGION_NAMES.index(name) for name in ("IoU", "precision", "recall"))
THIN_F = 0                                                            # thin_scores stacks F, recall, precision


def confusion(reference, predicted):
    """Pixel confusion matrix, rows are reference classes and columns predicted classes."""
    pairs = reference.ravel().astype(np.int64) * N_CLASSES + predicted.ravel()
    return np.bincount(pairs, minlength=N_CLASSES ** 2).reshape(N_CLASSES, N_CLASSES)


def region_scores(cm):
    """IoU, Dice, precision and recall per class from confusion counts of shape (..., classes, classes)."""
    cm = np.asarray(cm, np.float64)
    hit = np.diagonal(cm, axis1=-2, axis2=-1)
    ref, out = cm.sum(-1), cm.sum(-2)
    with np.errstate(divide="ignore", invalid="ignore"):
        scores = [np.where(ref + out > 0, hit / (ref + out - hit), np.nan),
                  np.where(ref + out > 0, 2 * hit / (ref + out), np.nan),
                  np.where(out > 0, hit / out, np.nan),
                  np.where(ref > 0, hit / ref, np.nan)]
    return np.stack(scores, axis=-2)


def mean_defined(values, axis=-1):
    """Mean over the defined entries; NaN when none is defined."""
    values = np.asarray(values, np.float64)
    ok = np.isfinite(values)
    count = ok.sum(axis)
    return np.where(count > 0, np.where(ok, values, 0.0).sum(axis) / np.maximum(count, 1), np.nan)


def mean_strict(values, axis=-1):
    """Mean that is NaN as soon as one entry is undefined."""
    return np.asarray(values, np.float64).mean(axis)


def thin_counts(reference_c, predicted_c):
    """Counts on the canvas with shape (radii, classes, 4): thin reference pixels, those predicted as the class,
    thin pixels of the predicted region, those that are the class in the reference."""
    counts = np.zeros((len(CFG.thin_radii), N_CLASSES, 4), np.int64)
    for k in FOREGROUND:
        ref, out = reference_c == k, predicted_c == k
        for j, radius in enumerate(CFG.thin_radii):
            thin_ref, thin_out = thin_parts(ref, radius), thin_parts(out, radius)
            counts[j, k] = thin_ref.sum(), (thin_ref & out).sum(), thin_out.sum(), (thin_out & ref).sum()
    return counts


def thin_scores(counts):
    """Thin-part F, recall and precision per class from counts of shape (..., classes, 4)."""
    c = np.asarray(counts, np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(c[..., 0] > 0, c[..., 1] / c[..., 0], np.nan)
        precision = np.where(c[..., 2] > 0, c[..., 3] / c[..., 2], np.nan)
        r, p = np.nan_to_num(recall), np.nan_to_num(precision)
        f = np.where(r + p > 0, 2 * r * p / (r + p), 0.0)
    f = np.where(np.isnan(recall) & np.isnan(precision), np.nan, f)
    out = np.stack([f, recall, precision], axis=-2)
    out[..., 0] = np.nan                                  # background has no thin score
    return out


def as_percent(value):
    return "n/a" if not np.isfinite(value) else f"{100 * value:.1f}"


def mean_and_sd(values):
    """Seed mean and sample standard deviation (n minus 1 in the denominator) in percent, or n/a if any seed is undefined."""
    values = np.asarray(values, np.float64)
    if not np.isfinite(values).all():
        return "n/a"
    spread = f"{100 * values.std(ddof=1):.1f}" if len(values) > 1 else "n/a"
    return f"{100 * values.mean():.1f} +/- {spread}"


check = region_scores(confusion(np.array([0, 1, 1, 4]), np.array([0, 1, 0, 0])))
assert check[IOU, 1] == 0.5 and check[IOU, 4] == 0.0 and np.isnan(check[IOU, 2])
assert np.isnan(check[PRECISION, 4]) and check[RECALL, 4] == 0.0 and np.isnan(check[RECALL, 3])
assert np.isnan(mean_strict(check[PRECISION, 1:])) and mean_defined(check[IOU, 1:]) == 0.25
line = np.zeros((40, 40), bool)
line[20, 5:35] = True
block = np.zeros((40, 40), bool)
block[5:35, 5:35] = True
assert thin_parts(line, 1).sum() == line.sum() and thin_parts(block, 2).sum() <= 0.03 * block.sum()
assert thin_parts(np.ones((10, 10), bool), 2).sum() == 0
chair_line = np.where(line, 3, 0).astype(np.uint8)
perfect = thin_scores(thin_counts(chair_line, chair_line))
missed = thin_scores(thin_counts(chair_line, np.zeros_like(chair_line)))
assert perfect[0, THIN_F, 3] == 1.0 and np.isnan(perfect[0, THIN_F, 2]) and missed[0, THIN_F, 3] == 0.0
assert as_percent(np.nan) == "n/a" and mean_and_sd([0.5, np.nan]) == "n/a"
print("score conventions hold on the hand-checked cases")

# %%
IMAGENET = torchvision.models.VGG11_BN_Weights.IMAGENET1K_V1
PIXEL_MEAN = np.array(IMAGENET.transforms().mean, np.float32)
PIXEL_STD = np.array(IMAGENET.transforms().std, np.float32)


def to_input(rgb):
    """RGB uint8 array to a normalised CHW tensor, the same way for training and evaluation."""
    return torch.from_numpy(((rgb.astype(np.float32) / 255 - PIXEL_MEAN) / PIXEL_STD).transpose(2, 0, 1).copy())


class TrainingCrops(torch.utils.data.Dataset):
    """One epoch is a fixed plan of image draws. Item `position` of epoch `epoch` is fully determined by
    (seed, epoch, position), which is what keeps the arms paired."""

    def __init__(self, ids, seed):
        self.ids, self.seed = np.asarray(ids), seed
        boost = np.where(PIXELS[[ROW[i] for i in ids], RAREST] > 0, CFG.rare_image_boost, 1.0)
        self.draw_prob = boost / boost.sum()
        self.length = len(ids) // CFG.batch * CFG.batch
        self.start_epoch(1)

    def start_epoch(self, epoch):
        self.epoch = epoch
        self.plan = np.random.default_rng([self.seed, epoch]).choice(self.ids, size=self.length, p=self.draw_prob)

    def __len__(self):
        return self.length

    def __getitem__(self, position):
        iid = int(self.plan[position])
        rng = np.random.default_rng([self.seed, self.epoch, position])
        side = int(round(CFG.canvas * rng.uniform(*CFG.scale_range)))
        image = Image.open(io.BytesIO(BLOBS[IMAGE[iid]["file_name"]])).convert("RGB").resize((side, side), Image.BILINEAR)
        labels = np.asarray(Image.fromarray(LABEL[iid]).resize((side, side), Image.NEAREST))
        slack = side - CFG.canvas
        top, left = (int(v) for v in rng.integers(0, slack + 1, 2))
        present = [k for k in RARITY if (labels == k).any()]
        if present and rng.random() < CFG.anchor_crop_prob:
            # place the window so that it contains one pixel of the rarest class in this image
            ys, xs = np.nonzero(labels == present[0])
            pick = int(rng.integers(len(ys)))
            top = int(rng.integers(max(0, ys[pick] - CFG.canvas + 1), min(ys[pick], slack) + 1))
            left = int(rng.integers(max(0, xs[pick] - CFG.canvas + 1), min(xs[pick], slack) + 1))
        image = image.crop((left, top, left + CFG.canvas, top + CFG.canvas))
        labels = labels[top:top + CFG.canvas, left:left + CFG.canvas]
        for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
            image = enhancer(image).enhance(rng.uniform(*CFG.jitter_range))
        pixels = np.asarray(image)
        if rng.random() < 0.5:
            pixels, labels = pixels[:, ::-1], labels[:, ::-1]
        return to_input(pixels), torch.from_numpy(labels.astype(np.int64))


probe = TrainingCrops(TRAIN, CFG.seeds[0])
shown = [int(p) for p in np.flatnonzero(PIXELS[[ROW[int(i)] for i in probe.plan], RAREST] > 0)[:3]]
shown = (shown + [p for p in range(6) if p not in shown])[:6]
fig, axes = plt.subplots(2, len(shown), figsize=(2.7 * len(shown), 5.6))
for col, position in enumerate(shown):
    x, y = probe[position]
    rgb = ((x.numpy().transpose(1, 2, 0) * PIXEL_STD + PIXEL_MEAN).clip(0, 1) * 255).astype(np.uint8)
    axes[0, col].imshow(rgb)
    axes[1, col].imshow(overlay(rgb, y.numpy().astype(np.uint8)))
    axes[0, col].set_title(f"train {int(probe.plan[position])}")
for ax in axes.ravel():
    ax.axis("off")
fig.suptitle(f"training crops of seed {CFG.seeds[0]}, epoch 1: input above, labels below")
fig.legend(handles=LEGEND, loc="lower center", ncol=N_CLASSES, frameon=False)
fig.tight_layout(rect=(0, 0.05, 1, 1))
save_figure(fig, "training-crops.png", dpi=90)

crop_clock = np.array([int((probe[p][1] == CLOCK).sum()) for p in range(len(probe))])
whole_clock = np.array([int((to_canvas(LABEL[i]) == CLOCK).sum()) for i in TRAIN])
CROP_CHECK = pd.DataFrame({
    "share that contains clock (%)": [100 * (whole_clock > 0).mean(), 100 * (crop_clock > 0).mean()],
    "median clock pixels where present": [np.median(whole_clock[whole_clock > 0]) if whole_clock.any() else np.nan,
                                          np.median(crop_clock[crop_clock > 0]) if crop_clock.any() else np.nan],
    "clock share of all pixels (%)": [100 * whole_clock.sum() / (len(TRAIN) * CFG.canvas ** 2),
                                      100 * crop_clock.sum() / (len(probe) * CFG.canvas ** 2)]},
    index=["training images resized whole", f"one epoch of crops (seed {CFG.seeds[0]})"]).round(2)
CROP_CHECK.to_csv(OUT / "crop_check.csv")
CROP_CHECK

# %%
def conv_pair(c_in, c_out):
    layers = []
    for a, b in ((c_in, c_out), (c_out, c_out)):
        layers += [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


class UpFuse(nn.Module):
    """Decoder step: upsample to the size of the skip, concatenate it, two 3x3 convolutions."""

    def __init__(self, c_below, c_skip, c_out):
        super().__init__()
        self.mix = conv_pair(c_below + c_skip, c_out)

    def forward(self, below, skip):
        below = F.interpolate(below, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.mix(torch.cat([below, skip], dim=1))


class SkipUNet(nn.Module):
    """U-Net on the VGG11-BN feature extractor. `dropped` holds the skip strides that are fed as zeros."""

    def __init__(self, dropped=(), pretrained=True):
        super().__init__()
        features = torchvision.models.vgg11_bn(weights=IMAGENET if pretrained else None).features
        pools = [n for n, layer in enumerate(features) if isinstance(layer, nn.MaxPool2d)]
        starts = [0] + [n + 1 for n in pools[:-1]]
        self.stages = nn.ModuleList(features[a:b] for a, b in zip(starts, pools))
        widths = [[m for m in stage if isinstance(m, nn.Conv2d)][-1].out_channels for stage in self.stages]
        assert len(self.stages) == len(CFG.skip_strides) == len(CFG.decoder_widths)
        self.pool = nn.MaxPool2d(2)
        self.bridge = conv_pair(widths[-1], widths[-1])
        steps, below = [], widths[-1]
        for skip_width, out_width in zip(widths[::-1], CFG.decoder_widths):
            steps.append(UpFuse(below, skip_width, out_width))
            below = out_width
        self.decoder = nn.ModuleList(steps)
        self.head = nn.Conv2d(below, N_CLASSES, 1)
        self.dropped = tuple(dropped)

    def parameter_groups(self, lr_encoder, lr_decoder):
        """The pretrained encoder and the new layers as two optimiser groups with their own learning rates."""
        new_layers = [*self.bridge.parameters(), *self.decoder.parameters(), *self.head.parameters()]
        return [{"params": list(self.stages.parameters()), "lr": lr_encoder}, {"params": new_layers, "lr": lr_decoder}]

    def forward(self, x):
        skips = []
        for n, stage in enumerate(self.stages):
            x = stage(x if n == 0 else self.pool(x))
            skips.append(x)
        x = self.bridge(self.pool(x))
        for step, stride, skip in zip(self.decoder, CFG.skip_strides[::-1], skips[::-1]):
            x = step(x, torch.zeros_like(skip) if stride in self.dropped else skip)
        return self.head(x)


@contextmanager
def knockout(model, strides):
    """Feed zeros for extra skip strides while the block runs, then restore the model."""
    kept = model.dropped
    model.dropped = tuple(sorted(set(kept) | set(strides)))
    try:
        yield model
    finally:
        model.dropped = kept


arch_rows = {}
for arm in ARMS:
    torch.manual_seed(CFG.seeds[0])
    net = SkipUNet(CFG.arms[arm], pretrained=False).eval()
    encoder_group, new_group = net.parameter_groups(0.0, 0.0)
    with torch.no_grad():
        out_shape = tuple(net(torch.zeros(1, 3, CFG.canvas, CFG.canvas)).shape)
        checksum = float(sum(p.double().sum() for p in net.parameters()))
    arch_rows[arm] = {"skips fed as zeros (strides)": str(CFG.arms[arm]) if CFG.arms[arm] else "none",
                      "encoder parameters": sum(p.numel() for p in encoder_group["params"]),
                      "decoder and head parameters": sum(p.numel() for p in new_group["params"]),
                      "all parameters": sum(p.numel() for p in net.parameters()),
                      "output shape": str(out_shape),
                      "initial weight checksum": round(checksum, 6)}
ARCHITECTURE = pd.DataFrame(arch_rows).T
assert ARCHITECTURE["all parameters"].nunique() == 1 and ARCHITECTURE["initial weight checksum"].nunique() == 1, \
    "the arms must share parameter count and initial weights"
assert all(r["encoder parameters"] + r["decoder and head parameters"] == r["all parameters"] for r in arch_rows.values())
write_json("architecture.json", arch_rows)
del net
ARCHITECTURE

# %%
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def predict(model, rgb):
    """Class labels for one RGB image: on the original grid and on the network canvas."""
    square = np.asarray(Image.fromarray(rgb).resize((CFG.canvas, CFG.canvas), Image.BILINEAR))
    logits = model(to_input(square)[None].to(DEVICE)).float()
    full = F.interpolate(logits, size=rgb.shape[:2], mode="bilinear", align_corners=False)
    return full.argmax(1)[0].cpu().numpy().astype(np.uint8), logits.argmax(1)[0].cpu().numpy().astype(np.uint8)


def score_images(model, ids, with_thin=False):
    """Per-image confusion matrices at original resolution, and thin-part counts on the canvas if asked for."""
    model.eval()
    matrices, thin = [], []
    for iid in ids:
        labels_full, labels_canvas = predict(model, load_rgb(iid))
        matrices.append(confusion(LABEL[iid], labels_full))
        if with_thin:
            thin.append(thin_counts(to_canvas(LABEL[iid]), labels_canvas))
    return np.stack(matrices), (np.stack(thin) if with_thin else None)


def train_one_epoch(model, loader, optimiser, schedule, scaler, class_weight):
    """One pass over the epoch plan. Returns the mean training loss."""
    model.train()
    total = 0.0
    for images, labels in loader:
        images, labels = images.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
            logits = model(images)
        loss = F.cross_entropy(logits.float(), labels, weight=class_weight)
        optimiser.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimiser)
        scaler.update()
        schedule.step()
        total += loss.item()
    return total / len(loader)


def epoch_line(tag, entry, note=""):
    clock = entry["val_iou"][CLOCK]
    return (f"{tag:>22} | epoch {entry['epoch']:3d} | loss {entry['loss']:.4f} | val mIoU 4 classes "
            f"{entry['val_miou4']:.4f} | 3 classes {entry['val_miou3']:.4f} | clock IoU {clock:.4f} | "
            f"{entry['seconds']:.0f} s{note}")


def run_hash(arm, seed, learning_rates, epochs):
    key = json.dumps([CFG_TEXT, SPLIT_HASH, arm, seed, list(learning_rates), epochs])
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def save_whole(obj, path):
    """Write to a temporary name first, so an interrupted session never leaves half a file under the real name."""
    partial = path.with_name(path.name + ".part")
    torch.save(obj, partial)
    partial.replace(path)


def load_saved_run(state_file, best_file, wanted):
    """The saved state of a run, or None unless it has the wanted hash and its best checkpoint matches its history."""
    if not (state_file.exists() and best_file.exists()):
        return None
    state = torch.load(state_file, map_location="cpu", weights_only=True)
    kept = torch.load(best_file, map_location="cpu", weights_only=True)
    best_entry = max(state["history"], key=lambda h: (h["val_miou4"], -h["epoch"]))
    same = state["hash"] == wanted and kept["hash"] == wanted and kept["epoch"] == best_entry["epoch"]
    return state if same else None


def train_run(tag, arm, seed, learning_rates, epochs):
    """Train one model, or continue or reuse a saved run with the same hash. Returns the run record."""
    folder = CKPT / tag
    folder.mkdir(parents=True, exist_ok=True)
    state_file, best_file = folder / "state.pt", folder / "best.pt"
    wanted = run_hash(arm, seed, learning_rates, epochs)
    state = load_saved_run(state_file, best_file, wanted)
    if state is None and state_file.exists():
        print(f"{tag}: the saved run does not match the current configuration and is ignored")

    history = state["history"] if state else []
    for entry in history:
        print(epoch_line(tag, entry, " (from the saved history)"))
    if len(history) < epochs:
        seed_everything(seed)
        model = SkipUNet(CFG.arms[arm]).to(DEVICE)
        optimiser = torch.optim.SGD(model.parameter_groups(*learning_rates), momentum=CFG.momentum, nesterov=True,
                                    weight_decay=CFG.weight_decay)
        data = TrainingCrops(TRAIN, seed)
        loader = torch.utils.data.DataLoader(data, batch_size=CFG.batch, shuffle=False, drop_last=True,
                                             num_workers=WORKERS, pin_memory=USE_AMP)
        updates = epochs * len(loader)
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimiser, lambda step: max(0.0, 1 - step / updates) ** CFG.poly_power)
        scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
        class_weight = torch.tensor(ENET_WEIGHT, device=DEVICE)
        if state:
            model.load_state_dict(state["model"])
            optimiser.load_state_dict(state["optimiser"])
            schedule.load_state_dict(state["schedule"])
            scaler.load_state_dict(state["scaler"])
        best = max((h["val_miou4"] for h in history), default=-1.0)
        for epoch in range(len(history) + 1, epochs + 1):
            started = time.time()
            data.start_epoch(epoch)
            loss = train_one_epoch(model, loader, optimiser, schedule, scaler, class_weight)
            val_matrix = score_images(model, VAL)[0].sum(0)
            val_iou = region_scores(val_matrix)[IOU]
            entry = {"epoch": epoch, "loss": float(loss), "val_miou4": float(mean_defined(val_iou[FOREGROUND])),
                     "val_miou3": float(mean_defined(val_iou[CORE])), "val_iou": [float(v) for v in val_iou],
                     "lr_decoder": float(schedule.get_last_lr()[1]), "seconds": time.time() - started}
            history.append(entry)
            print(epoch_line(tag, entry), flush=True)
            improved = entry["val_miou4"] > best
            if improved:
                best = entry["val_miou4"]
                save_whole({"weights": model.state_dict(), "arm": arm, "dropped": list(CFG.arms[arm]), "seed": seed,
                            "epoch": epoch, "val_miou4": best, "val_confusion": val_matrix.tolist(),
                            "canvas": CFG.canvas, "names": NAMES, "hash": wanted}, best_file)
            finished = epoch == epochs
            # a snapshot goes with every new best checkpoint, so the two files always describe the same epochs
            if finished or improved or epoch % CFG.state_every == 0:
                snapshot = {} if finished else {"model": model.state_dict(), "optimiser": optimiser.state_dict(),
                                                "schedule": schedule.state_dict(), "scaler": scaler.state_dict()}
                save_whole({"hash": wanted, "history": history, **snapshot}, state_file)
        del model, optimiser

    kept = torch.load(best_file, map_location="cpu", weights_only=True)
    best_entry = max(history, key=lambda h: (h["val_miou4"], -h["epoch"]))
    assert kept["hash"] == wanted and kept["epoch"] == best_entry["epoch"], f"{tag}: checkpoint and history disagree"
    record = {"tag": tag, "arm": arm, "seed": seed, "learning_rates": list(learning_rates), "epochs": epochs,
              "updates": epochs * (len(TRAIN) // CFG.batch), "hash": wanted, "best_epoch": best_entry["epoch"],
              "best_val_miou4": best_entry["val_miou4"], "best_val_miou3": best_entry["val_miou3"],
              "best_val_iou": best_entry["val_iou"], "val_confusion_at_best_epoch": kept["val_confusion"],
              "minutes": sum(h["seconds"] for h in history) / 60, "history": history}
    write_json(f"runs/{tag}/history.json", record)
    pd.DataFrame(kept["val_confusion"], index=NAMES, columns=NAMES).to_csv(OUT / "runs" / tag / "val_confusion.csv")
    return record

# %%
def wait_for_gpu():
    if USE_AMP:
        torch.cuda.synchronize()


seed_everything(CFG.pilot_seed)      # also switches cuDNN to the deterministic mode the real runs use
timing_model = SkipUNet(CFG.arms[BASE_ARM], pretrained=False).to(DEVICE)
timing_data = TrainingCrops(TRAIN, CFG.pilot_seed)
timing_loader = torch.utils.data.DataLoader(timing_data, batch_size=CFG.batch, shuffle=False, drop_last=True,
                                            num_workers=WORKERS, pin_memory=USE_AMP)
timing_optimiser = torch.optim.SGD(timing_model.parameter_groups(*CFG.lr_options["split"]), momentum=CFG.momentum,
                                   nesterov=True)
timing_scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
timing_model.train()
marks = []
for step, (images, labels) in enumerate(timing_loader):
    images, labels = images.to(DEVICE), labels.to(DEVICE)
    with torch.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
        logits = timing_model(images)
    loss = F.cross_entropy(logits.float(), labels, weight=torch.tensor(ENET_WEIGHT, device=DEVICE))
    timing_optimiser.zero_grad(set_to_none=True)
    timing_scaler.scale(loss).backward()
    timing_scaler.step(timing_optimiser)
    timing_scaler.update()
    wait_for_gpu()
    marks.append(time.time())
    if step == CFG.timing_steps:
        break
SECONDS_PER_STEP = float(np.diff(marks).mean())

timed_ids = VAL[:2 * CFG.batch]
wait_for_gpu()
started = time.time()
score_images(timing_model, timed_ids, with_thin=True)
wait_for_gpu()
SECONDS_PER_IMAGE = (time.time() - started) / len(timed_ids)
del timing_model, timing_optimiser, timing_loader

STEPS_PER_EPOCH = len(TRAIN) // CFG.batch
epoch_seconds = STEPS_PER_EPOCH * SECONDS_PER_STEP + len(VAL) * SECONDS_PER_IMAGE
main_runs = len(ARMS) * len(CFG.seeds)
test_passes = main_runs + (len(ARMS) - 1) * len(CFG.seeds) + 2          # every run, the knockouts, comparator and gallery
PROJECTION = {
    "seconds per training step": SECONDS_PER_STEP, "seconds per evaluated image": SECONDS_PER_IMAGE,
    "updates per run": STEPS_PER_EPOCH * CFG.epochs,
    "minutes so far": (time.time() - T0) / 60,
    "minutes for the learning-rate pilot": len(CFG.lr_options) * CFG.pilot_epochs * epoch_seconds / 60,
    "minutes for the main runs": main_runs * CFG.epochs * epoch_seconds / 60,
    "minutes for the test passes": test_passes * len(TEST) * SECONDS_PER_IMAGE / 60}
PROJECTION["projected total minutes"] = sum(v for k, v in PROJECTION.items() if k.startswith("minutes"))
PROJECTION["session budget minutes"] = CFG.session_minutes
PROJECTION["inside the budget"] = bool(PROJECTION["projected total minutes"] <= CFG.session_minutes)
write_json("timing_projection.json", PROJECTION)
print(f"{SECONDS_PER_STEP:.3f} s per step of {CFG.batch} images, {SECONDS_PER_IMAGE:.3f} s per evaluated image | "
      f"{STEPS_PER_EPOCH} steps per epoch, {PROJECTION['updates per run']} updates per run, {main_runs} runs")
print(f"projected total: {PROJECTION['projected total minutes']:.0f} min against a budget of "
      f"{CFG.session_minutes} min | inside the budget: {PROJECTION['inside the budget']}")

# %%
PILOT = {name: train_run(f"pilot-{name}", BASE_ARM, CFG.pilot_seed, rates, CFG.pilot_epochs)
         for name, rates in CFG.lr_options.items()}
LR_CHOICE = max(PILOT, key=lambda name: PILOT[name]["best_val_miou4"])
LEARNING_RATES = CFG.lr_options[LR_CHOICE]
PILOT_TABLE = pd.DataFrame({name: {"encoder rate": CFG.lr_options[name][0], "decoder rate": CFG.lr_options[name][1],
                                   "epochs": run["epochs"], "updates": run["updates"],
                                   "best val mIoU, 4 classes": run["best_val_miou4"],
                                   "val mIoU, 3 classes, same epoch": run["best_val_miou3"],
                                   "final training loss": run["history"][-1]["loss"],
                                   "minutes": run["minutes"]} for name, run in PILOT.items()}).T.round(4)
PILOT_TABLE = PILOT_TABLE.astype({"epochs": int, "updates": int})
write_json("lr_pilot.json", {"arm": BASE_ARM, "seed": CFG.pilot_seed, "rule": "higher best validation mIoU over "
                             "four classes, first candidate on a tie", "chosen": LR_CHOICE,
                             "learning_rates": LEARNING_RATES, "table": PILOT_TABLE.T.to_dict()})
print(f"chosen for all main runs: '{LR_CHOICE}' with encoder rate {LEARNING_RATES[0]} and decoder rate "
      f"{LEARNING_RATES[1]}")
PILOT_TABLE

# %%
RUNS = {}
for seed in CFG.seeds:
    for arm in ARMS:
        RUNS[arm, seed] = train_run(f"{arm}-seed{seed}", arm, seed, LEARNING_RATES, CFG.epochs)

RUN_TABLE = pd.DataFrame([{"arm": arm, "seed": seed, "updates": run["updates"], "best epoch": run["best_epoch"],
                           "best val mIoU, 4 classes": run["best_val_miou4"],
                           "val mIoU, 3 classes, same epoch": run["best_val_miou3"],
                           "val clock IoU, same epoch": run["best_val_iou"][CLOCK],
                           "minutes": run["minutes"]} for (arm, seed), run in RUNS.items()])
assert RUN_TABLE["updates"].nunique() == 1, "every run must have the same update budget"
RUN_TABLE.to_csv(OUT / "validation_per_run.csv", index=False)
RUN_TABLE.round(4)

# %%
fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
panels = (("loss", "training loss (weighted cross-entropy)", "loss"),
          ("val_miou4", "validation foreground mIoU, 4 classes (dot: kept epoch)", "mIoU"),
          ("clock", "validation clock IoU", "IoU"))
for (arm, seed), run in RUNS.items():
    epochs = [h["epoch"] for h in run["history"]]
    for ax, (key, _, _) in zip(axes, panels):
        values = [h["val_iou"][CLOCK] if key == "clock" else h[key] for h in run["history"]]
        ax.plot(epochs, values, color=ARM_COLOUR[arm], alpha=0.8, lw=1.3, label=arm if seed == CFG.seeds[0] else None)
    axes[1].plot(run["best_epoch"], run["best_val_miou4"], "o", color=ARM_COLOUR[arm], ms=7, mec="k")
for ax, (_, title, ylabel) in zip(axes, panels):
    ax.set(title=title, xlabel="epoch", ylabel=ylabel)
    ax.legend(title="arm (one line per seed)")
fig.tight_layout()
save_figure(fig, "learning-curves.png")

quarter = max(1, CFG.epochs // 4)


def quarter_mean(run, key, which):
    """Mean of a history value over the last quarter (which=1) or the quarter before it (which=2)."""
    rows = run["history"][-which * quarter:len(run["history"]) - (which - 1) * quarter]
    return float(np.mean([h[key] for h in rows])) if rows else float("nan")


flat_rows = {}
for arm in ARMS:
    runs = [RUNS[arm, s] for s in CFG.seeds]
    late, before = (np.mean([quarter_mean(r, "val_miou4", w) for r in runs]) for w in (1, 2))
    late_loss, before_loss = (np.mean([quarter_mean(r, "loss", w) for r in runs]) for w in (1, 2))
    first_clock = [next((h["epoch"] for h in r["history"] if h["val_iou"][CLOCK] > 0), None) for r in runs]
    flat_rows[arm] = {"val mIoU, quarter before last": round(before, 4), "val mIoU, last quarter": round(late, 4),
                      "change in val mIoU (pp)": round(100 * (late - before), 2),
                      "loss, quarter before last": round(before_loss, 4), "loss, last quarter": round(late_loss, 4),
                      "kept epochs by seed": str([r["best_epoch"] for r in runs]),
                      "first epoch with clock IoU above 0, by seed": str(["never" if e is None else e
                                                                         for e in first_clock])}
FLATNESS = pd.DataFrame(flat_rows).T
FLATNESS.to_csv(OUT / "flatness.csv")
print(f"each quarter is {quarter} of {CFG.epochs} epochs; values are means over {len(CFG.seeds)} seeds")
FLATNESS

# %%
by_arm = RUN_TABLE.groupby("arm", sort=False)
SELECTION_TABLE = pd.DataFrame({
    "val mIoU, 4 classes, mean": by_arm["best val mIoU, 4 classes"].mean(),
    "val mIoU, 4 classes, SD": by_arm["best val mIoU, 4 classes"].std(ddof=1),
    "val mIoU, 3 classes, mean": by_arm["val mIoU, 3 classes, same epoch"].mean(),
    "val mIoU, 3 classes, SD": by_arm["val mIoU, 3 classes, same epoch"].std(ddof=1),
    "val clock IoU, mean": by_arm["val clock IoU, same epoch"].mean(),
    "val clock IoU by seed": by_arm["val clock IoU, same epoch"].apply(lambda v: str([round(x, 3) for x in v]))})
ranking = SELECTION_TABLE["val mIoU, 4 classes, mean"].sort_values(ascending=False)
CHOSEN_ARM = ranking.index[0]
CHOSEN_SEED = max(CFG.seeds, key=lambda s: RUNS[CHOSEN_ARM, s]["best_val_miou4"])
CHOSEN_TAG = RUNS[CHOSEN_ARM, CHOSEN_SEED]["tag"]
MARGIN = float(ranking.iloc[0] - ranking.iloc[1])
THREE_CLASS_PICK = SELECTION_TABLE["val mIoU, 3 classes, mean"].idxmax()

SELECTED_FILE = OUT / "selected_model.pt"
shutil.copyfile(CKPT / CHOSEN_TAG / "best.pt", SELECTED_FILE)
SELECTED_SHA = hashlib.sha256(SELECTED_FILE.read_bytes()).hexdigest()
val_clock = CLOCK_PROFILE["val"]
write_json("selection.json", {
    "rule": "highest validation foreground mIoU over four classes, mean over seeds, then the best seed of that arm",
    "arm": CHOSEN_ARM, "seed": CHOSEN_SEED, "epoch": RUNS[CHOSEN_ARM, CHOSEN_SEED]["best_epoch"],
    "checkpoint": SELECTED_FILE.name, "checkpoint_sha256": SELECTED_SHA,
    "margin_over_runner_up": MARGIN, "runner_up": ranking.index[1], "three_class_pick": THREE_CLASS_PICK,
    "validation_clock_support": val_clock, "table": SELECTION_TABLE.T.to_dict(),
    "written_at_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())})
print(f"selected: arm '{CHOSEN_ARM}', seed {CHOSEN_SEED}, epoch {RUNS[CHOSEN_ARM, CHOSEN_SEED]['best_epoch']} | "
      f"checkpoint SHA-256 {SELECTED_SHA[:16]}...")
print(f"margin over the runner-up '{ranking.index[1]}': {100 * MARGIN:.2f} pp | seed SD of the chosen arm: "
      f"{100 * SELECTION_TABLE.loc[CHOSEN_ARM, 'val mIoU, 4 classes, SD']:.2f} pp, of the runner-up: "
      f"{100 * SELECTION_TABLE.loc[ranking.index[1], 'val mIoU, 4 classes, SD']:.2f} pp")
print(f"arm with the highest three-class mean: '{THREE_CLASS_PICK}' | same as the rule's choice: "
      f"{THREE_CLASS_PICK == CHOSEN_ARM}")
print(f"validation clock support: {val_clock['images']} images, {val_clock['pixels']} pixels, "
      f"{100 * val_clock['largest_image_share']:.1f}% of them in the single largest image")
SELECTION_TABLE.round(4)

# %%
assert (OUT / "selection.json").exists(), "the selection has to be on disk before the test set is scored"

SCORE_ROWS = NAMES[1:] + ["mean, 4 classes", "mean, person car chair"]
SCORE_COLUMNS = REGION_NAMES + [f"thin F (r={THIN_R})", f"thin recall (r={THIN_R})", f"thin precision (r={THIN_R})",
                                f"thin F (r={THIN_R2})"]
STRICT_COLUMNS = {"precision", "recall", f"thin recall (r={THIN_R})", f"thin precision (r={THIN_R})"}


def score_table(matrix, thin):
    """All scores of one model from a summed confusion matrix and summed thin counts (radii x classes x 4)."""
    thin_primary, thin_check = thin_scores(thin)
    per_class = np.vstack([region_scores(matrix), thin_primary, thin_check[THIN_F][None]])
    columns = {}
    for name, values in zip(SCORE_COLUMNS, per_class):
        mean = mean_strict if name in STRICT_COLUMNS else mean_defined
        columns[name] = [*values[FOREGROUND], float(mean(values[FOREGROUND])), float(mean(values[CORE]))]
    return pd.DataFrame(columns, index=SCORE_ROWS)


def load_model(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = SkipUNet(saved["dropped"], pretrained=False)
    model.load_state_dict(saved["weights"])
    return model.to(DEVICE).eval(), saved


TEST_CM, TEST_THIN, per_run = {}, {}, []
for (arm, seed), run in RUNS.items():
    model, _ = load_model(CKPT / run["tag"] / "best.pt")
    TEST_CM[arm, seed], TEST_THIN[arm, seed] = score_images(model, TEST, with_thin=True)
    np.savez_compressed(OUT / "runs" / run["tag"] / "test_confusion.npz", image_ids=np.array(TEST),
                        confusion=TEST_CM[arm, seed], thin_counts=TEST_THIN[arm, seed])
    pd.DataFrame(TEST_CM[arm, seed].sum(0), index=NAMES, columns=NAMES).to_csv(
        OUT / "runs" / run["tag"] / "test_confusion_sum.csv")
    table = score_table(TEST_CM[arm, seed].sum(0), TEST_THIN[arm, seed].sum(0))
    per_run.append(table.rename_axis("row").reset_index().assign(arm=arm, seed=seed))
    del model
PER_RUN = pd.concat(per_run, ignore_index=True)[["arm", "seed", "row", *SCORE_COLUMNS]]
PER_RUN.to_csv(OUT / "test_per_run.csv", index=False)

SUMMARY = (PER_RUN.groupby(["arm", "row"], sort=False)[SCORE_COLUMNS]
           .agg(lambda v: mean_and_sd(v.to_numpy())))
SUMMARY.to_csv(OUT / "test_summary.csv")
test_px = PIXELS[[ROW[i] for i in TEST]]
print("test support | images with the class:", {NAMES[k]: int((test_px[:, k] > 0).sum()) for k in FOREGROUND},
      "| reference pixels:", {NAMES[k]: int(test_px[:, k].sum()) for k in FOREGROUND})
print(f"table values: mean +/- sample SD over {len(CFG.seeds)} seeds, in percent; n/a = undefined in at least one seed")
SUMMARY

# %%
SCORE_LABELS = ([f"IoU {n}" for n in NAMES[1:]] + ["IoU mean, 4 classes", "IoU mean, 3 classes"]
                + [f"thin F {n}" for n in NAMES[1:]] + ["thin F mean, 4 classes", "thin F mean, 3 classes"])


def seed_scores(arm, picked):
    """Scores of every seed of an arm on the picked test images, shape (seeds, len(SCORE_LABELS))."""
    matrices = np.stack([TEST_CM[arm, s][picked].sum(0) for s in CFG.seeds])
    thin = np.stack([TEST_THIN[arm, s][picked, 0].sum(0) for s in CFG.seeds])        # primary radius
    iou = region_scores(matrices)[:, IOU]
    thin_f = thin_scores(thin)[:, THIN_F]
    return np.column_stack([iou[:, FOREGROUND], mean_defined(iou[:, FOREGROUND]), mean_defined(iou[:, CORE]),
                            thin_f[:, FOREGROUND], mean_defined(thin_f[:, FOREGROUND]), mean_defined(thin_f[:, CORE])])


def sample_sd(values):
    values = np.asarray(values, np.float64)
    return float(values.std(ddof=1)) if len(values) > 1 and np.isfinite(values).all() else float("nan")


all_test = np.arange(len(TEST))
SEED_SCORES = {arm: seed_scores(arm, all_test) for arm in ARMS}
SEED_DIFF = {arm: SEED_SCORES[arm] - SEED_SCORES[BASE_ARM] for arm in ARMS[1:]}
boot_rng = np.random.default_rng(CFG.boot_seed)
replicates = {arm: np.empty((CFG.boot_reps, len(SCORE_LABELS))) for arm in SEED_DIFF}
for rep in range(CFG.boot_reps):
    picked = boot_rng.integers(0, len(TEST), len(TEST))
    base = seed_scores(BASE_ARM, picked)
    for arm in SEED_DIFF:
        replicates[arm][rep] = mean_defined(seed_scores(arm, picked) - base, axis=0)

tail = (100 - CFG.boot_ci) / 2
boot_rows = []
for arm in SEED_DIFF:
    for j, label in enumerate(SCORE_LABELS):
        valid = replicates[arm][:, j][np.isfinite(replicates[arm][:, j])]
        low, high = np.percentile(valid, [tail, 100 - tail]) if len(valid) else (np.nan, np.nan)
        boot_rows.append({"contrast": f"{arm} minus {BASE_ARM}", "score": label,
                          "difference (pp)": 100 * float(mean_defined(SEED_DIFF[arm][:, j], axis=0)),
                          "CI low (pp)": 100 * low, "CI high (pp)": 100 * high,
                          "SD of the difference over seeds (pp)": 100 * sample_sd(SEED_DIFF[arm][:, j]),
                          f"SD of {BASE_ARM} over seeds (pp)": 100 * sample_sd(SEED_SCORES[BASE_ARM][:, j]),
                          "interval excludes zero": bool(low > 0 or high < 0),
                          "valid replicates": len(valid)})
BOOT = pd.DataFrame(boot_rows)
BOOT.to_csv(OUT / "bootstrap_vs_full.csv", index=False)
print(f"{CFG.boot_reps} replicates of {len(TEST)} test images, {CFG.boot_ci}% percentile interval, "
      f"differences averaged over {len(CFG.seeds)} paired seeds")
BOOT.round(2)

# %%
fig, axes = plt.subplots(1, 3, figsize=(18, 4.4), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
positions = np.arange(len(FOREGROUND))
bar_width = 0.8 / len(ARMS)
for ax, column in zip(axes, ("IoU", f"thin F (r={THIN_R})")):
    for n, arm in enumerate(ARMS):
        rows = PER_RUN[(PER_RUN["arm"] == arm) & PER_RUN["row"].isin(NAMES[1:])]
        stats = rows.groupby("row", sort=False)[column].agg(["mean", "std"]).reindex(NAMES[1:])
        ax.bar(positions + (n - (len(ARMS) - 1) / 2) * bar_width, 100 * stats["mean"], bar_width,
               yerr=100 * stats["std"].fillna(0), color=ARM_COLOUR[arm], edgecolor="k", lw=0.4, capsize=2, label=arm)
    ax.set_xticks(positions, NAMES[1:])
    ax.set(title=f"test {column}: mean over seeds, bars show the SD", xlabel="class", ylabel=f"{column} (%)")
    ax.legend(title="arm")
removed = [len(CFG.arms[arm]) for arm in SEED_DIFF]
for n, (label, colour) in enumerate((("IoU mean, 4 classes", "#332288"), ("thin F mean, 4 classes", "#CC6677"))):
    rows = BOOT[BOOT["score"] == label]
    centre = rows["difference (pp)"].to_numpy()
    axes[2].errorbar(np.array(removed) + (n - 0.5) * 0.12, centre,
                     yerr=[centre - rows["CI low (pp)"].to_numpy(), rows["CI high (pp)"].to_numpy() - centre],
                     fmt="o-", color=colour, capsize=4, label=label)
axes[2].axhline(0, color="k", lw=0.8)
axes[2].set_xticks(removed, [f"{arm}\n{n} skips zeroed" for arm, n in zip(SEED_DIFF, removed)])
axes[2].set(title=f"ablated minus {BASE_ARM}, paired bootstrap {CFG.boot_ci}% interval", xlabel="arm",
            ylabel="difference (percentage points)")
axes[2].legend()
fig.tight_layout()
save_figure(fig, "test-results.png")

# %%
knock_rows, knock_arrays = [], {}
for seed in CFG.seeds:
    model, _ = load_model(CKPT / RUNS[BASE_ARM, seed]["tag"] / "best.pt")
    base = score_table(TEST_CM[BASE_ARM, seed].sum(0), TEST_THIN[BASE_ARM, seed].sum(0))
    for arm in ARMS[1:]:
        with knockout(model, CFG.arms[arm]):
            matrices, thin = score_images(model, TEST, with_thin=True)
        knock_arrays[f"{arm}-seed{seed}-confusion"], knock_arrays[f"{arm}-seed{seed}-thin"] = matrices, thin
        knocked = score_table(matrices.sum(0), thin.sum(0))
        retrained = score_table(TEST_CM[arm, seed].sum(0), TEST_THIN[arm, seed].sum(0))
        for column, short in (("IoU", "IoU"), (f"thin F (r={THIN_R})", "thin F")):
            for kind, table in (("knockout", knocked), ("retrained", retrained)):
                knock_rows.append({"skips zeroed": arm, "seed": seed, "score": f"{short} mean, 4 classes",
                                   "model": kind, "change against full (pp)": 100 * (
                                       table.loc["mean, 4 classes", column] - base.loc["mean, 4 classes", column])})
    del model
np.savez_compressed(OUT / "knockout_confusion.npz", image_ids=np.array(TEST), **knock_arrays)
KNOCK = pd.DataFrame(knock_rows)
KNOCK.to_csv(OUT / "knockout_vs_retrained.csv", index=False)
KNOCK_SUMMARY = (KNOCK.groupby(["skips zeroed", "score", "model"], sort=False)["change against full (pp)"]
                 .agg(["mean", "std"]).rename(columns={"mean": "mean change (pp)", "std": "SD over seeds (pp)"}))
KNOCK_SUMMARY.round(2)

# %%
def image_thin_f(arm, seed):
    """Thin-part F per test image at the primary radius, pooled over the foreground classes."""
    counts = TEST_THIN[arm, seed][:, 0, 1:].sum(1).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.nan_to_num(counts[:, 1] / counts[:, 0])
        precision = np.nan_to_num(counts[:, 3] / counts[:, 2])
        f = np.where(recall + precision > 0, 2 * recall * precision / (recall + precision), 0.0)
    return np.where(counts[:, 0] + counts[:, 2] > 0, f, np.nan)


first_seed = CFG.seeds[0]
gap = image_thin_f(BASE_ARM, first_seed) - image_thin_f(DEEPEST_ARM, first_seed)
ranked = [int(j) for j in np.argsort(-np.nan_to_num(gap, nan=0.0), kind="stable") if np.isfinite(gap[j])]
helped = [j for j in ranked if gap[j] > 0][:CFG.gallery_rows[0]]
hurt = [j for j in ranked[::-1] if gap[j] < 0][:CFG.gallery_rows[1]]
GALLERY = pd.DataFrame([{"test image": TEST[j], "shallow skips": role,
                         f"thin F, {BASE_ARM} minus {DEEPEST_ARM} (pp)": round(100 * gap[j], 1)}
                        for role, group in (("helped", helped), ("hurt", hurt)) for j in group])
GALLERY.to_csv(OUT / "gallery_images.csv", index=False)

if len(GALLERY):
    models = {arm: load_model(CKPT / RUNS[arm, first_seed]["tag"] / "best.pt")[0] for arm in (BASE_ARM, DEEPEST_ARM)}
    window = CFG.canvas * 2 // 5
    fig, axes = plt.subplots(len(GALLERY), 4, figsize=(13, 3.3 * len(GALLERY)), squeeze=False)
    for row, j in zip(axes, helped + hurt):
        iid = TEST[j]
        rgb = load_rgb(iid)
        small = np.asarray(Image.fromarray(rgb).resize((CFG.canvas, CFG.canvas), Image.BILINEAR))
        reference = to_canvas(LABEL[iid])
        thin_ref = np.zeros(reference.shape, bool)
        for k in FOREGROUND:
            thin_ref |= thin_parts(reference == k, THIN_R)
        density = F.avg_pool2d(torch.from_numpy(thin_ref.astype(np.float32))[None, None], window, stride=1)[0, 0]
        top, left = (int(v) for v in np.unravel_index(int(density.argmax()), density.shape))
        crop = (slice(top, top + window), slice(left, left + window))
        row[0].imshow(small[crop])
        row[0].set_title(f"test {iid}\nthin F difference {100 * gap[j]:+.1f} pp")
        reference_view = overlay(small, reference)
        reference_view[thin_ref] = 0
        row[1].imshow(reference_view[crop])
        row[1].set_title("reference, thin parts in black")
        for ax, arm in zip(row[2:], models):
            guess = predict(models[arm], rgb)[1]
            view = overlay(small, guess)
            found = thin_ref & (guess == reference)
            view[found] = (0, 200, 0)
            view[thin_ref & ~found] = (230, 0, 0)
            ax.imshow(view[crop])
            ax.set_title(f"{arm}: {100 * found.sum() / max(thin_ref.sum(), 1):.0f}% of thin pixels found")
    for ax in axes.ravel():
        ax.axis("off")
    fig.legend(handles=LEGEND + [Patch(color=(0, 0.78, 0), label="thin, found"),
                                 Patch(color=(0.9, 0, 0), label="thin, missed")],
               loc="lower center", ncol=N_CLASSES + 2, frameon=False)
    fig.suptitle(f"seed {first_seed}: images where the shallow skips helped most (top) and hurt most (bottom)")
    fig.tight_layout(rect=(0, 0.03, 1, 0.98))
    save_figure(fig, "thin-gallery.png")
    del models
else:
    print("no test image differs in thin-part F between the two models, so there is no gallery")
GALLERY

# %%
def boot_row(arm, label):
    return BOOT[(BOOT["contrast"] == f"{arm} minus {BASE_ARM}") & (BOOT["score"] == label)].iloc[0]


def verdict(row):
    if not row["interval excludes zero"]:
        return "interval includes zero"
    return "lower without the skips" if row["difference (pp)"] < 0 else "higher without the skips"


def image_iou(arm):
    """Foreground IoU of every test image from counts pooled over seeds, over the classes its reference contains."""
    pooled = np.sum([TEST_CM[arm, s] for s in CFG.seeds], axis=0)
    iou = region_scores(pooled)[:, IOU]
    present = pooled.sum(-1) > 0
    return mean_defined(np.where(present, iou, np.nan)[:, FOREGROUND])


FACTS = {}
print("1. Does foreground IoU stay close to the full model?")
for arm in SEED_DIFF:
    for label in ("IoU mean, 4 classes", "IoU mean, 3 classes"):
        row = boot_row(arm, label)
        inside = abs(row["difference (pp)"]) <= row[f"SD of {BASE_ARM} over seeds (pp)"]
        FACTS[f"{arm} | {label}"] = row.drop(["contrast", "score"]).to_dict()
        print(f"   {arm} minus {BASE_ARM}, {label}: {row['difference (pp)']:+.2f} pp, {CFG.boot_ci}% interval "
              f"{row['CI low (pp)']:+.2f} to {row['CI high (pp)']:+.2f}, SD of the difference over seeds "
              f"{row['SD of the difference over seeds (pp)']:.2f}, SD of {BASE_ARM} over seeds "
              f"{row[f'SD of {BASE_ARM} over seeds (pp)']:.2f} | within one seed SD of {BASE_ARM}: {bool(inside)}")

print("\n2. Does the thin-part F fall, and further when the stride 4 skip goes too?")
thin_drop = {}
check = PER_RUN[PER_RUN["row"] == "mean, 4 classes"].groupby("arm")[f"thin F (r={THIN_R2})"].mean()
for arm in SEED_DIFF:
    row = boot_row(arm, "thin F mean, 4 classes")
    thin_drop[arm] = row["difference (pp)"]
    FACTS[f"{arm} | thin F mean, 4 classes"] = row.drop(["contrast", "score"]).to_dict()
    print(f"   {arm} minus {BASE_ARM}, thin F mean at r={THIN_R}: {row['difference (pp)']:+.2f} pp, interval "
          f"{row['CI low (pp)']:+.2f} to {row['CI high (pp)']:+.2f} ({verdict(row)}), SD of the difference over "
          f"seeds {row['SD of the difference over seeds (pp)']:.2f} | at the check radius r={THIN_R2}: "
          f"{100 * (check[arm] - check[BASE_ARM]):+.2f} pp")
drops = list(thin_drop.values())
ordered = all(later < earlier for earlier, later in zip([0.0] + drops, drops))
class_loss = {n: boot_row(DEEPEST_ARM, f"thin F {n}")["difference (pp)"] for n in NAMES[1:]}
FACTS["thin F falls with every further skip removed"] = bool(ordered)
FACTS["class with the largest thin share in training"] = max(THIN_AT_PRIMARY, key=THIN_AT_PRIMARY.get)
FACTS[f"class with the largest thin F loss in {DEEPEST_ARM}"] = min(class_loss, key=class_loss.get)
print(f"   thin F falls with every further skip removed: {ordered}")
print(f"   class with the largest thin share in training: {FACTS['class with the largest thin share in training']} | "
      f"class with the largest thin F loss in {DEEPEST_ARM}: {min(class_loss, key=class_loss.get)}")

print("\n3. Class by class (ablated minus full, pp, with the bootstrap verdict)")
CLASS_FACTS = pd.DataFrame([{"arm": arm, "class": n,
                             "IoU difference": round(boot_row(arm, f"IoU {n}")["difference (pp)"], 2),
                             "IoU verdict": verdict(boot_row(arm, f"IoU {n}")),
                             "thin F difference": round(boot_row(arm, f"thin F {n}")["difference (pp)"], 2),
                             "thin F verdict": verdict(boot_row(arm, f"thin F {n}"))}
                            for arm in SEED_DIFF for n in NAMES[1:]])
CLASS_FACTS.to_csv(OUT / "class_facts.csv", index=False)
display(CLASS_FACTS)

print("4. Test images helped and hurt (image-level foreground IoU, counts pooled over seeds, classes in the reference)")
base_image = image_iou(BASE_ARM)
for arm in SEED_DIFF:
    change = image_iou(arm) - base_image
    usable = np.isfinite(change)
    order = np.argsort(np.where(usable, change, 0.0), kind="stable")
    FACTS[f"{arm} | images"] = {"better without the skips": int((change[usable] > 0).sum()),
                               "worse without the skips": int((change[usable] < 0).sum()),
                               "unchanged": int((change[usable] == 0).sum()),
                               "without foreground in the reference": int((~usable).sum())}
    print(f"   {arm}: {FACTS[f'{arm} | images']} | largest losses at test images "
          f"{[TEST[j] for j in order[:3]]}, largest gains at {[TEST[j] for j in order[::-1][:3]]}")

print("\n5. Clock in pixels on the test set")
clock_rows = []
for (arm, seed), matrices in TEST_CM.items():
    total = matrices.sum(0)
    clock_rows.append({"arm": arm, "seed": seed, "reference clock pixels": int(total[CLOCK].sum()),
                       "predicted clock pixels": int(total[:, CLOCK].sum()),
                       "correct clock pixels": int(total[CLOCK, CLOCK]),
                       "test images with any correct clock pixel": int((matrices[:, CLOCK, CLOCK] > 0).sum())})
CLOCK_FACTS = pd.DataFrame(clock_rows)
CLOCK_FACTS.to_csv(OUT / "clock_facts.csv", index=False)
print(f"   test: {CLOCK_PROFILE['test']['images']} clock images, {CLOCK_PROFILE['test']['pixels']} pixels, "
      f"{100 * CLOCK_PROFILE['test']['largest_image_share']:.1f}% in the largest image | validation: "
      f"{CLOCK_PROFILE['val']['images']} images, {CLOCK_PROFILE['val']['pixels']} pixels, "
      f"{100 * CLOCK_PROFILE['val']['largest_image_share']:.1f}% in the largest image")
display(CLOCK_FACTS)

print("6. The model chosen on validation, seen on test")
labels = ["IoU mean, 4 classes", "IoU mean, 3 classes", "thin F mean, 4 classes"]
arm_means = pd.DataFrame({label: {arm: 100 * float(mean_defined(SEED_SCORES[arm][:, SCORE_LABELS.index(label)], axis=0))
                                  for arm in ARMS} for label in labels})
run_scores = {(arm, s): SEED_SCORES[arm][n, SCORE_LABELS.index(labels[0])]
              for arm in ARMS for n, s in enumerate(CFG.seeds)}
rank = 1 + sum(v > run_scores[CHOSEN_ARM, CHOSEN_SEED] for v in run_scores.values())
FACTS["selection on test"] = {"chosen arm": CHOSEN_ARM, "chosen seed": CHOSEN_SEED,
                              "best arm on test by IoU mean, 4 classes": arm_means[labels[0]].idxmax(),
                              "best arm on test by thin F mean": arm_means[labels[2]].idxmax(),
                              "rank of the chosen run among all runs": int(rank), "runs": len(run_scores)}
print(f"   chosen on validation: {CHOSEN_ARM}, seed {CHOSEN_SEED} | best arm on test by four-class IoU: "
      f"{arm_means[labels[0]].idxmax()} | by three-class IoU: {arm_means[labels[1]].idxmax()} | by thin F: "
      f"{arm_means[labels[2]].idxmax()} | the chosen run ranks {rank} of {len(run_scores)} runs on test four-class IoU")
display(arm_means.round(2))

print("7. Knockout beside retraining (mean change against full over seeds, pp)")
display(KNOCK_SUMMARY.round(2))
write_json("discussion_facts.json", FACTS)

# %%
reference_weights = torchvision.models.segmentation.DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1
reference_model = torchvision.models.segmentation.deeplabv3_resnet50(weights=reference_weights).to(DEVICE).eval()
voc_names = reference_weights.meta["categories"]
to_my_label = torch.zeros(len(voc_names), dtype=torch.long)
for k in CORE:
    to_my_label[voc_names.index(NAMES[k])] = k
prepare = reference_weights.transforms()

ref_matrices, ref_thin = [], []
with torch.no_grad():
    for iid in TEST:
        rgb = load_rgb(iid)
        logits = reference_model(prepare(torch.from_numpy(rgb.copy()).permute(2, 0, 1))[None].to(DEVICE))["out"]
        logits = F.interpolate(logits.float(), size=rgb.shape[:2], mode="bilinear", align_corners=False)
        labels = to_my_label[logits.argmax(1)[0].cpu()].numpy().astype(np.uint8)
        ref_matrices.append(confusion(LABEL[iid], labels))
        ref_thin.append(thin_counts(to_canvas(LABEL[iid]), to_canvas(labels)))
reference_table = score_table(np.sum(ref_matrices, 0), np.sum(ref_thin, 0))
reference_parameters = sum(p.numel() for p in reference_model.parameters())
del reference_model

core_rows = [NAMES[k] for k in CORE] + ["mean, person car chair"]
chosen_runs = PER_RUN[PER_RUN["arm"] == CHOSEN_ARM]
chosen_mean = chosen_runs.groupby("row", sort=False)[SCORE_COLUMNS].mean()
chosen_run = chosen_runs[chosen_runs["seed"] == CHOSEN_SEED].set_index("row")
thin_column = f"thin F (r={THIN_R})"
COMPARISON = pd.DataFrame({
    "DeepLabV3 IoU": reference_table.loc[core_rows, "IoU"],
    f"{CHOSEN_ARM} IoU, seed mean": chosen_mean.loc[core_rows, "IoU"],
    f"{CHOSEN_ARM} IoU, selected run": chosen_run.loc[core_rows, "IoU"],
    "IoU gap to the seed mean (pp)": reference_table.loc[core_rows, "IoU"] - chosen_mean.loc[core_rows, "IoU"],
    "DeepLabV3 thin F": reference_table.loc[core_rows, thin_column],
    f"{CHOSEN_ARM} thin F, seed mean": chosen_mean.loc[core_rows, thin_column],
    "thin F gap to the seed mean (pp)": reference_table.loc[core_rows, thin_column]
                                        - chosen_mean.loc[core_rows, thin_column]}).mul(100).round(1)
COMPARISON.to_csv(OUT / "comparator.csv")
write_json("comparator.json", {"model": "torchvision DeepLabV3-ResNet50, COCO_WITH_VOC_LABELS_V1, no training here",
                               "parameters": reference_parameters,
                               "my_parameters": int(ARCHITECTURE["all parameters"].iloc[0]),
                               "scores": reference_table.loc[core_rows].to_dict(),
                               "confusion": np.sum(ref_matrices, 0)})
print(f"parameters: DeepLabV3-ResNet50 {reference_parameters:,} | my U-Net {int(ARCHITECTURE['all parameters'].iloc[0]):,} "
      f"| clock is not scored for the comparator | values in percent, gaps in percentage points")
COMPARISON

# %%
DEPLOYED, DEPLOYED_INFO = load_model(SELECTED_FILE)
assert hashlib.sha256(SELECTED_FILE.read_bytes()).hexdigest() == SELECTED_SHA, "the selected checkpoint changed"


def segment_image(path, out_dir=OUT / "inference"):
    """Segment an image file with the selected model. Returns the label map at the original size and saves
    the label map and an overlay with a class legend in out_dir."""
    path, out_dir = Path(path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(path) as picture:
        rgb = np.asarray(ImageOps.exif_transpose(picture).convert("RGB"))
    labels = predict(DEPLOYED, rgb)[0]
    Image.fromarray(labels).save(out_dir / f"{path.stem}-labels.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, view, title in zip(axes, (rgb, overlay(rgb, labels)), (path.name, "predicted classes")):
        ax.imshow(view)
        ax.set_title(title)
        ax.axis("off")
    fig.legend(handles=LEGEND, loc="lower center", ncol=N_CLASSES, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out_dir / f"{path.stem}-overlay.png", dpi=90)
    plt.close(fig)
    return labels


sample = OUT / "inference" / f"test-image-{TEST[0]}.jpg"
sample.parent.mkdir(parents=True, exist_ok=True)
sample.write_bytes(BLOBS[IMAGE[TEST[0]]["file_name"]])
sample_labels = segment_image(sample)
print(f"model in use: {DEPLOYED_INFO['arm']}, seed {DEPLOYED_INFO['seed']}, epoch {DEPLOYED_INFO['epoch']} | "
      f"{sample.name}: label map of shape {sample_labels.shape}, labels present "
      f"{[NAMES[k] for k in np.unique(sample_labels)]}")
display(Image.open(sample.parent / f"{sample.stem}-overlay.png"))

# %%
assert (OUT / "selection.json").exists() and (OUT / "test_summary.csv").exists(), \
    "selection and test scoring come before the Gemini pictures"
GEMINI_DIR, GEMINI_ZIP = Path("gemini"), Path("Gemini-images.zip")
PICTURE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}


def gemini_pictures():
    if not GEMINI_DIR.exists():
        return []
    return sorted(p for p in GEMINI_DIR.rglob("*") if p.suffix.lower() in PICTURE_TYPES and not p.name.startswith("."))


if not gemini_pictures() and GEMINI_ZIP.exists():
    with zipfile.ZipFile(GEMINI_ZIP) as archive:
        archive.extractall(GEMINI_DIR)
pictures = gemini_pictures()
if pictures:
    per_row = min(5, len(pictures))
    grid_rows = math.ceil(len(pictures) / per_row)
    fig, axes = plt.subplots(2 * grid_rows, per_row, figsize=(3.2 * per_row, 4.4 * grid_rows), squeeze=False)
    share_rows = []
    for n, path in enumerate(pictures):
        labels = segment_image(path, OUT / "gemini")
        with Image.open(path) as picture:
            rgb = np.asarray(ImageOps.exif_transpose(picture).convert("RGB"))
        r, c = 2 * (n // per_row), n % per_row
        axes[r, c].imshow(rgb)
        axes[r, c].set_title(path.name)
        axes[r + 1, c].imshow(overlay(rgb, labels))
        share_rows.append({"picture": path.name, "width": rgb.shape[1], "height": rgb.shape[0],
                           **{f"{NAMES[k]} (%)": 100 * float((labels == k).mean()) for k in range(N_CLASSES)}})
    for ax in axes.ravel():
        ax.axis("off")
    fig.legend(handles=LEGEND, loc="lower center", ncol=N_CLASSES, frameon=False)
    fig.suptitle(f"Gemini pictures and the prediction of the selected model ({CHOSEN_ARM}, seed {CHOSEN_SEED})")
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    save_figure(fig, "gemini-grid.png", dpi=90)
    GEMINI_SHARES = pd.DataFrame(share_rows)
    GEMINI_SHARES.to_csv(OUT / "gemini_class_shares.csv", index=False)
    if (GEMINI_DIR / "prompts.txt").exists():
        shutil.copyfile(GEMINI_DIR / "prompts.txt", OUT / "gemini" / "prompts.txt")
    print(f"{len(pictures)} pictures segmented | pictures in which each class takes any pixels:",
          {NAMES[k]: int((GEMINI_SHARES[f"{NAMES[k]} (%)"] > 0).sum()) for k in FOREGROUND})
    display(GEMINI_SHARES.round(2))
else:
    print(f"No pictures found in {GEMINI_DIR.name}/ and no {GEMINI_ZIP.name} in the working folder. "
          "Add them and run this cell again.")

# %%
packed = sorted(p for p in OUT.rglob("*") if p.is_file())
with zipfile.ZipFile(EVIDENCE_ZIP, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in packed:
        archive.write(path, path.as_posix())
print(f"{EVIDENCE_ZIP.name}: {len(packed)} files, {EVIDENCE_ZIP.stat().st_size / 1e6:.1f} MB, MD5 "
      f"{hashlib.md5(EVIDENCE_ZIP.read_bytes()).hexdigest()}")
print(f"session time: {(time.time() - T0) / 60:.1f} min from the settings cell to here")
if ON_COLAB:
    from google.colab import files
    files.download(EVIDENCE_ZIP.name)
