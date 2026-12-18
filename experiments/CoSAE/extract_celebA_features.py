import os, gc, sys, requests

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root, on any machine
os.chdir(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)
from src.paths import GREGOIRE_DIR

from PIL import Image

import numpy as np
import torch
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Dataset

from transformers import (
    # AutoProcessor, LlavaForConditionalGeneration,
    ViTModel, ViTImageProcessor,
    SiglipModel, SiglipProcessor,
    Dinov2Model, AutoImageProcessor
)
from datasets import load_dataset

import nnsight
from nnsight import NNsight

import overcomplete

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_curve
from sklearn.preprocessing import StandardScaler

from tqdm import tqdm
import time

from matplotlib import pyplot as plt

import pickle
from datetime import datetime

import wandb

from src.utils import SAE_loss, _train_cycle_isoE

def free():
    gc.collect()
    torch.cuda.empty_cache()

os.environ["TOKENIZERS_PARALLELISM"] = "false"

split = "train"
out_dir = os.path.join(f"{GREGOIRE_DIR}/CelebA_featres", split)
os.makedirs(out_dir, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_grad_enabled(False)

vit_name = "google/vit-base-patch16-224"
dinov2_name = "facebook/dinov2-base"
siglip_name = "google/siglip-base-patch16-224"

vit = ViTModel.from_pretrained(vit_name).to(device)
vit.eval()
vit_processor = ViTImageProcessor.from_pretrained(vit_name)

dinov2 = Dinov2Model.from_pretrained(dinov2_name).to(device)
dinov2.eval()
dinov2_processor = AutoImageProcessor.from_pretrained(dinov2_name)

siglip = SiglipModel.from_pretrained(siglip_name).to(device)
siglip.eval()
siglip_processor = SiglipProcessor.from_pretrained(siglip_name)

d_model = 768

vit_feats, dino_feats, siglip_feats = [], [], []
labels_to_save = []

ATTR_NAMES = [
    '5_o_Clock_Shadow','Arched_Eyebrows','Attractive','Bags_Under_Eyes','Bald',
    'Bangs','Big_Lips','Big_Nose','Black_Hair','Blond_Hair','Blurry','Brown_Hair',
    'Bushy_Eyebrows','Chubby','Double_Chin','Eyeglasses','Goatee','Gray_Hair',
    'Heavy_Makeup','High_Cheekbones','Male','Mouth_Slightly_Open','Mustache',
    'Narrow_Eyes','No_Beard','Oval_Face','Pale_Skin','Pointy_Nose',
    'Receding_Hairline','Rosy_Cheeks','Sideburns','Smiling','Straight_Hair',
    'Wavy_Hair','Wearing_Earrings','Wearing_Hat','Wearing_Lipstick',
    'Wearing_Necklace','Wearing_Necktie','Young'
]

def collate_fn(batch):
    images = [x["image"].convert("RGB") for x in batch]

    labels = torch.stack(
        [torch.tensor([int(x[a]) for a in ATTR_NAMES], dtype=torch.int8)
         for x in batch]
    )

    return {"image": images, "labels": labels}

dataset = load_dataset("flwrlabs/celeba", split=split)
loader = DataLoader(
    dataset,
    batch_size=256,
    shuffle=False,
    num_workers=8,
    pin_memory=True,
    collate_fn=collate_fn
)

@torch.no_grad()
def flush(name, chunks):
    path = os.path.join(out_dir, f"{name}.pt")
    # if os.path.exists(path):
    #     prev = torch.load(path, map_location="cpu")
    #     chunks = [prev] + chunks
    torch.save(torch.cat(chunks, dim=0), path)
    # chunks.clear()

for i, batch in enumerate(tqdm(loader)):
    images = list(batch["image"])

    x = vit_processor(images=images, return_tensors="pt").to(device)
    vit_cls = vit(**x).last_hidden_state[:, 0].half().cpu()
    vit_feats.append(vit_cls)

    x = dinov2_processor(images=images, return_tensors="pt").to(device)
    dino_cls = dinov2(**x).last_hidden_state[:, 0].half().cpu()
    dino_feats.append(dino_cls)

    x = siglip_processor(images=images, return_tensors="pt").to(device)
    siglip_cls = siglip.get_image_features(**x).half().cpu()
    siglip_feats.append(siglip_cls)

    labels_to_save.append(batch["labels"])

    # if (i + 1) % 100 == 0:
    #     flush("vit", vit_feats)
    #     flush("dinov2", dino_feats)
    #     flush("siglip", siglip_feats)
    #     gc.collect()

flush("vit", vit_feats)
flush("dinov2", dino_feats)
flush("siglip", siglip_feats)
flush("labels", labels_to_save)