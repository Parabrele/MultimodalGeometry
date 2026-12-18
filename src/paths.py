"""
Machine-specific paths, in one place.

The machine is detected automatically (see `detect_machine`). To force one, set the
environment variable MMG_MACHINE (e.g. `export MMG_MACHINE=oscar`). Check what was
detected with `python -m src.paths`.

Machines:
    z6     Serre lab workstation (serrez6). Lab storage mounted at /media/data_cifs/projects.
           Other lab workstations with the same mount are detected as z6 too.
    oscar  Brown CCV cluster. Lab storage mounted at /files22_lrsresearch/CLPS_Serre_Lab/projects
           (older scripts also used /cifs/data/tserre_lrs/projects/projects, which looks like
           another mount of the same storage).
    deel   Older DEEL machines, with datasets under /datasets/shared_datasets.

Paths only one machine has (e.g. DEEL's fashion_iq, oscar's shared LAION shards) are
defined once and are simply missing elsewhere, as before.
"""
import os
import warnings

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ----------------------------------------------------------------------------------------
# Machine detection
# ----------------------------------------------------------------------------------------

# probed in order; the first existing directory decides the machine
_MARKERS = [
    ("oscar", "/oscar/data"),
    ("z6", "/media/data_cifs/projects"),
    ("deel", "/datasets/shared_datasets"),
]


def detect_machine():
    forced = os.environ.get("MMG_MACHINE")
    if forced:
        if forced not in _ROOTS:
            raise ValueError(f"MMG_MACHINE={forced!r} unknown, expected one of {sorted(_ROOTS)}")
        return forced
    for name, marker in _MARKERS:
        if os.path.isdir(marker):
            return name
    warnings.warn("src.paths: could not detect the machine, using z6 paths. "
                  "Set MMG_MACHINE to choose.")
    return "z6"


# ----------------------------------------------------------------------------------------
# Per-machine roots
# ----------------------------------------------------------------------------------------

_Z6_LAB = "/media/data_cifs/projects"
_OSCAR_LAB = "/files22_lrsresearch/CLPS_Serre_Lab/projects"
_OSCAR_LAB_CIFS = "/cifs/data/tserre_lrs/projects/projects"
_DEEL_DATASETS = "/datasets/shared_datasets"

_ROOTS = {
    "z6": dict(
        lab=_Z6_LAB,
        checkpoints=os.path.join(PROJECT_ROOT, "checkpoints"),
        coco=f"{_Z6_LAB}/prj_multimodal/coco",
        coco_embeddings=f"{_Z6_LAB}/prj_multimodal/coco/embeddings",
        laion400m=f"{_Z6_LAB}/prj_multimodal/LAION400M",
        imagenet_embeddings=f"{_Z6_LAB}/multimodal/imagenet/embeddings",
        imagenet_ilsvrc=f"{_Z6_LAB}/prj_video_imagenet/imagenet/ILSVRC/Data/CLS-LOC",
        imagenet_ilsvrc_val="val2",
        sharegpt4v=f"{_Z6_LAB}/prj_multimodal/ShareGPT4V/data",
    ),
    "oscar": dict(
        lab=_OSCAR_LAB,
        checkpoints="/oscar/data/tserre/Users/gdhimola/MultimodalGeometry/checkpoints",
        coco=f"{_OSCAR_LAB}/prj_multimodal/coco",
        coco_embeddings=f"{_OSCAR_LAB}/prj_multimodal/coco/embeddings",
        laion400m=f"{_OSCAR_LAB}/prj_multimodal/LAION400M",
        imagenet_embeddings=f"{_OSCAR_LAB}/multimodal/imagenet/embeddings",
        imagenet_ilsvrc=f"{_OSCAR_LAB}/prj_video_imagenet/imagenet/ILSVRC/Data/CLS-LOC",
        imagenet_ilsvrc_val="val2",
        sharegpt4v=f"{_OSCAR_LAB_CIFS}/prj_multimodal/ShareGPT4V/data",
    ),
    "deel": dict(
        lab=_Z6_LAB,  # no lab storage on DEEL machines: lab paths simply do not exist there
        checkpoints=os.path.join(PROJECT_ROOT, "checkpoints"),
        coco=f"{_DEEL_DATASETS}/coco",
        coco_embeddings="./coco/embeddings",
        laion400m=f"{_DEEL_DATASETS}/LAION400M",
        imagenet_embeddings="./imagenet/embeddings",
        imagenet_ilsvrc=f"{_DEEL_DATASETS}/imagenet/ILSVRC/Data/CLS-LOC",
        imagenet_ilsvrc_val="val",
        sharegpt4v=f"{_Z6_LAB}/prj_multimodal/ShareGPT4V/data",
    ),
}

MACHINE = detect_machine()
_R = _ROOTS[MACHINE]

# ----------------------------------------------------------------------------------------
# Paths used in the code (no trailing slashes)
# ----------------------------------------------------------------------------------------

CHECKPOINTS_DIR = _R["checkpoints"]            # SAE checkpoints of the U2SAE / CoSAE scripts

LAB_DIR = _R["lab"]                            # Serre lab project storage
GREGOIRE_DIR = f"{LAB_DIR}/prj_multimodal/gregoire"   # extracted features, coco, waterbirds, CelebA, llm activations, ...
VIDEO_IMAGENET_DIR = f"{LAB_DIR}/prj_video_imagenet"
IMAGENET_DIR = f"{VIDEO_IMAGENET_DIR}/mae/data/imagenet"   # ImageFolder layout, {train,val}

SHAREGPT4V_DIR = _R["sharegpt4v"]
LAION400M_DIR = _R["laion400m"]                # contains embeddings/<model_name>/
COCO_DIR = _R["coco"]                          # contains annotations/, train2017/
COCO_EMBEDDINGS_DIR = _R["coco_embeddings"]
IMAGENET_EMBEDDINGS_DIR = _R["imagenet_embeddings"]
IMAGENET_ILSVRC_DIR = _R["imagenet_ilsvrc"]    # ILSVRC/Data/CLS-LOC, contains train/ and the val folder below
IMAGENET_ILSVRC_VAL = _R["imagenet_ilsvrc_val"]

# single-machine data, same path everywhere
DEEL_DATASETS_DIR = _DEEL_DATASETS             # DEEL: fashion_iq, LAION400M images/captions, coco, ...
OSCAR_LAION_SHARDS_DIR = "/oscar/data/shared/laion/400m/laion400m"   # oscar: LAION webdataset shards


def summary():
    names = [k for k, v in globals().items() if k.isupper() and isinstance(v, str)]
    width = max(map(len, names))
    lines = [f"{n:<{width}} = {globals()[n]}" + ("" if n == "MACHINE" or os.path.exists(globals()[n]) else "   (missing)")
             for n in names]
    return "\n".join(lines)


if __name__ == "__main__":
    print(summary())
