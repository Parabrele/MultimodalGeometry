# extract DinoV2 large and roberta

# ----------
# Imports
# ----------

import os, gc, sys, requests

PROJECT_ROOT = "/oscar/data/tserre/Users/gdhimola/MultimodalGeometry"
os.chdir(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

import asyncio
from io import BytesIO
from PIL import Image

import numpy as np
import torch
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Dataset

from pycocotools.coco import COCO

from transformers import (
    AutoTokenizer, AutoModel,
    Dinov2Model, AutoImageProcessor
)
from datasets import load_dataset
import webdataset as wds

import nnsight
from nnsight import NNsight

import overcomplete

from tqdm import tqdm

# ----------
# Set up
# ----------

os.environ["TOKENIZERS_PARALLELISM"] = "false"

root = "/cifs/data/tserre_lrs/projects/projects/prj_video_imagenet/mae/data/imagenet"
split = "train"
out_dir = os.path.join("/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/laion6m_features", split)
os.makedirs(out_dir, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_grad_enabled(False)

# ----------
# Model Loading
# ----------

dinov2_name = "facebook/dinov2-large"
dinov2 = Dinov2Model.from_pretrained(dinov2_name).to(device)
dinov2.eval()
dinov2_processor = AutoImageProcessor.from_pretrained(dinov2_name)

tokenizer = AutoTokenizer.from_pretrained('sentence-transformers/all-roberta-large-v1')
roberta = AutoModel.from_pretrained('sentence-transformers/all-roberta-large-v1').to(device)
roberta.eval()

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0] #First element of model_output contains all token embeddings
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

# ----------
# COCO extraction
# ----------

def run_coco_extraction():
    annFile = f"/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/coco/annotations/captions_{split}2017.json"
    image_dir = f"/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/coco/{split}2017"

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

    def collate_fn(batch):
        imgs, captions = zip(*batch)
        return list(imgs), list(captions)

    coco_dataset = CocoCaptionDataset(data)
    loader = DataLoader(
        coco_dataset,
        batch_size=256,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        collate_fn=collate_fn,
    )
        
    roberta_feats = []
    dino_feats = []

    for images, captions in tqdm(loader):
        # txt extraction
        encoded_input = tokenizer(captions, padding=True, truncation=True, return_tensors='pt')
        encoded_input = {k: v.to(device) for k, v in encoded_input.items()}
        model_output = roberta(**encoded_input)
        sentence_embeddings = mean_pooling(model_output, encoded_input['attention_mask'])
        sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)
        roberta_feats.append(sentence_embeddings)

        # img extraction
        x = dinov2_processor(images=images, return_tensors="pt").to(device)
        dino_cls = dinov2(**x).last_hidden_state[:, 0].half().cpu()
        dino_feats.append(dino_cls)

    @torch.no_grad()
    def flush(name, chunks):
        path = os.path.join(out_dir, f"{name}.pt")
        torch.save(torch.cat(chunks, dim=0), path)

    flush("roberta_txt", roberta_feats)
    flush("dinov2_img", dino_feats)


# run_coco_extraction()

# ----------
# LAION Loading
# ----------

def run_laion6m_extraction():
    def collate_fn(batch):
        imgs, captions = zip(*batch)
        return list(imgs), list(captions)

    dataset = (
        wds.WebDataset("/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/laion6m_wds/{00000..00559}.tar")
        .decode("pil")
        .to_tuple("jpg", "txt")
    )

    loader = DataLoader(
        dataset,
        batch_size=256,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        collate_fn=collate_fn,
    )
    
    os.makedirs(out_dir, exist_ok=True)

    shard_size = 10_000  # number of samples per shard
    roberta_buf, dino_buf = [], []
    n_in_shard = 0
    shard_id = 0

    def gpu_mem():
        free, total = torch.cuda.mem_get_info()
        used = total - free
        return used, total

    def fmt_mem(x):
        return f"{x / 1024**3:.2f} GB"


    @torch.no_grad()
    def flush():
        nonlocal roberta_buf, dino_buf, shard_id, n_in_shard

        if n_in_shard == 0:
            return
        
        used, total = gpu_mem()
        print(f"[flush {shard_id:05d}] BEFORE: {fmt_mem(used)} / {fmt_mem(total)}")

        torch.save(
            torch.cat(roberta_buf, dim=0),
            os.path.join(out_dir, f"roberta_txt_{shard_id:05d}.pt"),
        )
        torch.save(
            torch.cat(dino_buf, dim=0),
            os.path.join(out_dir, f"dinov2_img_{shard_id:05d}.pt"),
        )

        roberta_buf.clear()
        dino_buf.clear()
        n_in_shard = 0
        shard_id += 1

        torch.cuda.empty_cache()

        used, total = gpu_mem()
        print(f"[flush {shard_id:05d}] AFTER : {fmt_mem(used)} / {fmt_mem(total)}", flush=True)

    for images, captions in tqdm(loader):
        # --- text ---
        encoded = tokenizer(captions, padding=True, truncation=True, return_tensors='pt')
        encoded = {k: v.to(device) for k, v in encoded.items()}
        out = roberta(**encoded)
        txt = mean_pooling(out, encoded['attention_mask'])
        txt = torch.nn.functional.normalize(txt, p=2, dim=1).half().cpu()

        # --- image ---
        x = dinov2_processor(images=images, return_tensors="pt").to(device)
        img = dinov2(**x).last_hidden_state[:, 0].half().cpu()

        roberta_buf.append(txt)
        dino_buf.append(img)

        n_in_shard += txt.size(0)

        if n_in_shard >= shard_size:
            flush()

    flush()  # final partial shard

run_laion6m_extraction()

# ----------
# Imagenet class embeddings
# ----------

def extract_imagenet_class_embeddings():
    import json
    import urllib.request
    from pathlib import Path

    imagenet_templates = [
        'a bad photo of a {}.',
        'a photo of many {}.',
        'a sculpture of a {}.',
        'a photo of the hard to see {}.',
        'a low resolution photo of the {}.',
        'a rendering of a {}.',
        'graffiti of a {}.',
        'a bad photo of the {}.',
        'a cropped photo of the {}.',
        'a tattoo of a {}.',
        'the embroidered {}.',
        'a photo of a hard to see {}.',
        'a bright photo of a {}.',
        'a photo of a clean {}.',
        'a photo of a dirty {}.',
        'a dark photo of the {}.',
        'a drawing of a {}.',
        'a photo of my {}.',
        'the plastic {}.',
        'a photo of the cool {}.',
        'a close-up photo of a {}.',
        'a black and white photo of the {}.',
        'a painting of the {}.',
        'a painting of a {}.',
        'a pixelated photo of the {}.',
        'a sculpture of the {}.',
        'a bright photo of the {}.',
        'a cropped photo of a {}.',
        'a plastic {}.',
        'a photo of the dirty {}.',
        'a jpeg corrupted photo of a {}.',
        'a blurry photo of the {}.',
        'a photo of the {}.',
        'a good photo of the {}.',
        'a rendering of the {}.',
        'a {} in a video game.',
        'a photo of one {}.',
        'a doodle of a {}.',
        'a close-up photo of the {}.',
        'a photo of a {}.',
        'the origami {}.',
        'the {} in a video game.',
        'a sketch of a {}.',
        'a doodle of the {}.',
        'a origami {}.',
        'a low resolution photo of a {}.',
        'the toy {}.',
        'a rendition of the {}.',
        'a photo of the clean {}.',
        'a photo of a large {}.',
        'a rendition of a {}.',
        'a photo of a nice {}.',
        'a photo of a weird {}.',
        'a blurry photo of a {}.',
        'a cartoon {}.',
        'art of a {}.',
        'a sketch of the {}.',
        'a embroidered {}.',
        'a pixelated photo of a {}.',
        'itap of the {}.',
        'a jpeg corrupted photo of the {}.',
        'a good photo of a {}.',
        'a plushie {}.',
        'a photo of the nice {}.',
        'a photo of the small {}.',
        'a photo of the weird {}.',
        'the cartoon {}.',
        'art of the {}.',
        'a drawing of the {}.',
        'a photo of the large {}.',
        'a black and white photo of a {}.',
        'the plushie {}.',
        'a dark photo of a {}.',
        'itap of a {}.',
        'graffiti of the {}.',
        'a toy {}.',
        'itap of my {}.',
        'a photo of a cool {}.',
        'a photo of a small {}.',
        'a tattoo of the {}.',
    ]

    def get_class_to_idx(path):
        subdirs = sorted([p.name for p in Path(path).iterdir() if p.is_dir()])
        return {name: idx for idx, name in enumerate(subdirs)}

    class2idxpath = '/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_video_imagenet/imagenet/ILSVRC/Data/CLS-LOC/val2'
    class_to_idx = get_class_to_idx(class2idxpath)
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    classes_path = '/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/imagenet_features/roberta_labels.pt'

    url = "https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json"
    with urllib.request.urlopen(url) as f:
        class_index = json.load(f)

    wnid_to_label = {v[0]: v[1] for v in class_index.values()}
    idx_to_label = {k: wnid_to_label[v] for k, v in idx_to_class.items()}

    class_features = []
    for k, v in tqdm(idx_to_label.items()):
        formatted = v.replace("_", " ").strip().lower()
        this_class_prompts = []
        for template in imagenet_templates:
            prompt = template.format(formatted)
            this_class_prompts.append(prompt)
            
        encoded_input = tokenizer(this_class_prompts, padding=True, truncation=True, return_tensors='pt')
        encoded_input = {k: v.to(device) for k, v in encoded_input.items()}
        model_output = roberta(**encoded_input)
        sentence_embeddings = mean_pooling(model_output, encoded_input['attention_mask'])
        this_class_features = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)
        # mean & normalize :
        class_ensemble = this_class_features.mean(dim=0)
        class_ensemble /= class_ensemble.norm()
        class_features.append(class_ensemble)
    classes_features = torch.stack(class_features, dim=0)
    print(classes_features.shape)
    torch.save(classes_features, classes_path)

# extract_imagenet_class_embeddings()
