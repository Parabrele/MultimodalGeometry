import os, gc, sys, requests

PROJECT_ROOT = "/oscar/data/tserre/Users/gdhimola/MultimodalGeometry"
os.chdir(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

from PIL import Image

import numpy as np
import torch
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Dataset

from pycocotools.coco import COCO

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

root = "/cifs/data/tserre_lrs/projects/projects/prj_video_imagenet/mae/data/imagenet"
split = "val"
out_dir = os.path.join("/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/coco_img_features", split)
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

annFile = "/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/coco/annotations/captions_val2017.json"
image_dir = "/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/coco/val2017"

coco = COCO(annFile)

# Prepare image-caption pairs
data = []
for img_id in coco.getImgIds():
    img_info = coco.loadImgs(img_id)[0]
    file_path = os.path.join(image_dir, img_info['file_name'])
    captions = [ann['caption'] for ann in coco.loadAnns(coco.getAnnIds(imgIds=img_id))]
    for caption in captions:
        data.append((file_path, caption))
        break


class CocoCaptionDataset(torch.utils.data.Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path, caption = self.data[idx]
        I = Image.open(img_path)
        if I.mode != 'RGB':
            I = I.convert('RGB')
        return I, caption

coco_dataset = CocoCaptionDataset(data)
loader = DataLoader(
    coco_dataset,
    batch_size=256,
    shuffle=False,
    num_workers=8,
    pin_memory=True,
    collate_fn=lambda b: [x[0] for x in b],
)

@torch.no_grad()
def flush(name, chunks):
    path = os.path.join(out_dir, f"{name}.pt")
    # if os.path.exists(path):
    #     prev = torch.load(path, map_location="cpu")
    #     chunks = [prev] + chunks
    torch.save(torch.cat(chunks, dim=0), path)
    # chunks.clear()

for i, images in enumerate(tqdm(loader)):
    images = [img.convert("RGB") for img in images]

    x = vit_processor(images=images, return_tensors="pt").to(device)
    vit_cls = vit(**x).last_hidden_state[:, 0].half().cpu()
    vit_feats.append(vit_cls)

    x = dinov2_processor(images=images, return_tensors="pt").to(device)
    dino_cls = dinov2(**x).last_hidden_state[:, 0].half().cpu()
    dino_feats.append(dino_cls)

    x = siglip_processor(images=images, return_tensors="pt").to(device)
    siglip_cls = siglip.get_image_features(**x).half().cpu()
    siglip_feats.append(siglip_cls)

    # if (i + 1) % 100 == 0:
    #     flush("vit", vit_feats)
    #     flush("dinov2", dino_feats)
    #     flush("siglip", siglip_feats)
    #     gc.collect()

flush("vit", vit_feats)
flush("dinov2", dino_feats)
flush("siglip", siglip_feats)
