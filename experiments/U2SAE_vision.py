import os, gc, sys

PROJECT_ROOT = "/oscar/data/tserre/Users/gdhimola/MultimodalGeometry"
os.chdir(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

from functools import partial

import numpy as np
import torch
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Dataset

import overcomplete
from overcomplete.metrics import r2_score

from tqdm import tqdm

import pandas as pd
import pickle
from datetime import datetime

import wandb

from src.utils import SAE_loss, _train_cycle_isoE
from src.SAEBench_utils import loss_multiclass, loss_siglip_for_vision
from src.SAEBench import (
    get_translation_R2_matrix, get_translation_Faith_matrix,
    get_probing_recovered_translation_score, get_sparse_probing_translation_score,
    get_unlearning_translation, get_scr_translation, get_tpp_translation,
)

def free():
    gc.collect()
    torch.cuda.empty_cache()

os.environ["TOKENIZERS_PARALLELISM"] = "false"

device = "cuda" if torch.cuda.is_available() else "cpu"

# imagenet :
# images :
imagenet_train_vit_path = "/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/imagenet_features/train/vit.pt"
imagenet_train_dinov2_path = "/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/imagenet_features/train/dinov2.pt"
imagenet_train_siglip_path = "/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/imagenet_features/train/siglip.pt"

imagenet_val_vit_path = "/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/imagenet_features/val/vit.pt"
imagenet_val_dinov2_path = "/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/imagenet_features/val/dinov2.pt"
imagenet_val_siglip_path = "/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/imagenet_features/val/siglip.pt"

# labels :
try:
    train_labels = torch.load("/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/imagenet_features/train/labels.pt", map_location="cpu")
    val_labels = torch.load("/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/imagenet_features/val/labels.pt", map_location="cpu")
#if files not found :
except FileNotFoundError:
    # create label tensors
    _dataset = ImageFolder("/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_video_imagenet/mae/data/imagenet/train")
    train_labels = torch.tensor(_dataset.targets)   # shape (N,)
    _dataset = ImageFolder("/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_video_imagenet/mae/data/imagenet/val")
    val_labels = torch.tensor(_dataset.targets)   # shape (N,)
    # save label tensors
    torch.save(train_labels, "/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/imagenet_features/train/labels.pt")
    torch.save(val_labels, "/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/imagenet_features/val/labels.pt")

# coco :
# images :
coco_val_img_vit_path = "/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/coco_img_features/val/vit.pt"
coco_val_img_dinov2_path = "/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/coco_img_features/val/dinov2.pt"
coco_val_img_siglip_path = "/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/coco_img_features/val/siglip.pt"

# captions :
coco_val_cap_siglip_path = "/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/coco_txt_features/val/siglip.pt"

# waterbirds :

wb_root = "/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/waterbirds"
wb_train_vit_path = wb_root + "/train/vit.pt"
wb_train_dinov2_path = wb_root + "/train/dinov2.pt"
wb_train_siglip_path = wb_root + "/train/siglip.pt"
wb_test_vit_path = wb_root + "/test/vit.pt"
wb_test_dinov2_path = wb_root + "/test/dinov2.pt"
wb_test_siglip_path = wb_root + "/test/siglip.pt"
df = pd.read_csv(os.path.join(wb_root, "waterbird_complete95_forest2water2/metadata.csv"))

y_all = torch.tensor(df["y"].values)        # bird type, shape : (total_ds_size,)
place_all = torch.tensor(df["place"].values)  # background, shape : (total_ds_size,)
split = torch.tensor(df["split"].values)  # shape : (total_ds_size,)

train_idx = split == 0
val_idx   = split == 1
test_idx  = split == 2

y_train, place_train = y_all[train_idx], place_all[train_idx]
y_val,   place_val   = y_all[val_idx],   place_all[val_idx]
y_test,  place_test  = y_all[test_idx],  place_all[test_idx]

print(f"train set :\n\ty {(y_train==0).sum()} - {(y_train==1).sum()}\n\tplace {(place_train==0).sum()} - {(place_train==1).sum()}")
print(f"test set :\n\ty {(y_test==0).sum()} - {(y_test==1).sum()}\n\tplace {(place_test==0).sum()} - {(place_test==1).sum()}")

# CelebA :

ca_root = "/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/CelebA_featres"
ca_train_labels = ca_root + "/train/labels.pt"
ca_train_vit = ca_root + "/train/vit.pt"
ca_train_dinov2 = ca_root + "/train/dinov2.pt"
ca_train_siglip = ca_root + "/train/siglip.pt"

# gather :
all_paths = [
             imagenet_train_vit_path, imagenet_train_dinov2_path, imagenet_train_siglip_path,
             imagenet_val_vit_path, imagenet_val_dinov2_path, imagenet_val_siglip_path,
             coco_val_img_vit_path, coco_val_img_dinov2_path, coco_val_img_siglip_path, coco_val_cap_siglip_path,
             wb_train_vit_path, wb_train_dinov2_path, wb_train_siglip_path,
             wb_test_vit_path, wb_test_dinov2_path, wb_test_siglip_path,
             ca_train_vit, ca_train_dinov2, ca_train_siglip, ca_train_labels,
            ]
print("loading all feature tensors...")
print("...")
all_feature_tensors = [torch.load(path, map_location="cpu") for path in all_paths]
print("Done.")

X_vit_train, X_dino_train, X_siglip_train = all_feature_tensors[:3]
X_vit_val, X_dino_val, X_siglip_val = all_feature_tensors[3:6]
X_vit_coco_val, X_dino_coco_val, X_siglip_coco_val, X_siglip_coco_val_txt = all_feature_tensors[6:10]
X_vit_wb_train, X_dino_wb_train, X_siglip_wb_train = all_feature_tensors[10:13]
X_vit_wb_test, X_dino_wb_test, X_siglip_wb_test = all_feature_tensors[13:16]
X_vit_ca_train, X_dino_ca_train, X_siglip_ca_train, Y_ca_train = all_feature_tensors[16:20]
Y_ca_train = Y_ca_train.float()

# make several datasets and dataloaders without loading several times the features. Load them once and have all datasets share a pointer.

d_model = 768

STANDARDIZE = True

class SAETrainDataset(Dataset):
    def __init__(self, X, perm=None, n_stats=50_000, seed=0, eps=1e-6):
        if isinstance(X, torch.Tensor):
            self.x = X # shape : (N, d_model)
            self.is_matched = torch.ones(self.x.shape[0], dtype=torch.bool) # default to all matched if not provided
        elif isinstance(X, tuple):
            self.x = X[0]
            self.is_matched = X[1]
        self.perm = perm
        self.eps = eps

        if STANDARDIZE:
            g = torch.Generator().manual_seed(seed)
            idx = torch.randperm(len(self.x), generator=g)[:n_stats]
            subset = self.x[idx].float()

            self.mean = subset.mean(dim=0)
            self.std = subset.std(dim=0).clamp_min(eps)
        else:
            self.mean = None
            self.std = None

    def __len__(self):
        return len(self.perm) if self.perm is not None else len(self.x)

    def __getitem__(self, i):
        j = self.perm[i] if self.perm is not None else i
        x = self.x[j]
        is_matched = self.is_matched[j]

        if self.mean is not None:
            x = (x - self.mean) / self.std

        return x, is_matched

class ImageNetDataset(Dataset):
    def __init__(self, X, Y, perm=None, n_stats=50_000, seed=0, eps=1e-6):
        self.x = X # set of CLS tokens. shape : (N, d_model)
        self.y = Y # set of labels. shape : (N,)
        self.perm = perm
        self.eps = eps
        
        if STANDARDIZE:
            g = torch.Generator().manual_seed(seed)
            idx = torch.randperm(len(self.x), generator=g)[:n_stats]
            subset = self.x[idx].float()

            self.mean = subset.mean(dim=0)
            self.std = subset.std(dim=0).clamp_min(eps)
        else:
            self.mean = None
            self.std = None

    def __len__(self):
        return len(self.perm) if self.perm is not None else len(self.x)

    def __getitem__(self, i):
        j = self.perm[i] if self.perm is not None else i
        x = self.x[j]
        y = self.y[j]

        if self.mean is not None:
            x = (x - self.mean) / self.std

        return x, y

class WaterbirdsDataset(Dataset):
    def __init__(self, X, Y1, Y2, perm=None, n_stats=50_000, seed=0, eps=1e-6):
        self.x = X # set of CLS tokens. shape : (N, d_model)
        self.y1 = Y1 # set of labels. shape : (N,)
        self.y2 = Y2 # set of labels. shape : (N,)
        self.perm = perm
        self.eps = eps
        
        if STANDARDIZE:
            g = torch.Generator().manual_seed(seed)
            idx = torch.randperm(len(self.x), generator=g)[:n_stats]
            subset = self.x[idx].float()

            self.mean = subset.mean(dim=0)
            self.std = subset.std(dim=0).clamp_min(eps)
        else:
            self.mean = None
            self.std = None

    def __len__(self):
        return len(self.perm) if self.perm is not None else len(self.x)

    def __getitem__(self, i):
        j = self.perm[i] if self.perm is not None else i
        x = self.x[j]
        y1 = self.y1[j]
        y2 = self.y2[j]

        if self.mean is not None:
            x = (x - self.mean) / self.std

        return x, y1, y2

class CocoDataset(Dataset):
    def __init__(self, X, Y, perm=None, n_stats=50_000, seed=0, eps=1e-6):
        self.x = X # set of img CLS tokens. shape : (N, d_model)
        self.y = Y # set of caption CLS tokens. shape : (N, d_model)
        self.perm = perm
        self.eps = eps
        
        # TODO : SAEs don't generalise to OOD, and they were trained on standardized features, so I have to standardize the coco features too...
        #        However, they require cosine similarities without centering... This does not alter too much the CLIP loss but still it would better to not have to do this.
        if STANDARDIZE:
            g = torch.Generator().manual_seed(seed)
            idx = torch.randperm(len(self.x), generator=g)[:n_stats]
            subset = self.x[idx].float()
            self.mean_x = subset.mean(dim=0)
            self.std_x = subset.std(dim=0).clamp_min(eps)
            
            subset = self.y[idx].float()
            self.mean_y = subset.mean(dim=0)
            self.std_y = subset.std(dim=0).clamp_min(eps)
        else:
            self.mean_x = None
            self.std_x = None
            self.mean_y = None
            self.std_y = None
            
    def __len__(self):
        return len(self.perm) if self.perm is not None else len(self.x)

    def __getitem__(self, i):
        j = self.perm[i] if self.perm is not None else i
        x = self.x[j]
        y = self.y[j]

        if self.mean_x is not None:
            x = (x - self.mean_x) / self.std_x
        if self.mean_y is not None:
            y = (y - self.mean_y) / self.std_y

        return x, y

def get_SAE_train_loaders(
        X_vit, X_dino, X_siglip,
        batch_size=1024, num_workers=4,
        match_prob=0.1,
        corrupt_prob=0.0,   # q: fraction of matched (A) pairs that are mislabeled (A_corr)
    ):
    vit_ds = SAETrainDataset(X_vit)

    N = len(vit_ds)
    perm = torch.randperm(N)
    perm2 = torch.randperm(N)
    is_matched = torch.zeros(N, dtype=torch.bool)
    is_matched[perm2[:int(N*match_prob)]] = True

    vit_ds.perm = perm.clone()
    vit_ds.is_matched = is_matched

    # --- corrupt a q-fraction of the matched positions (A_corr) ---
    # These stay labeled as is_matched=True, but the dino/siglip perms are
    # reshuffled among themselves at these positions, so they no longer point
    # to the same underlying sample as vit (i.e. they're mislabeled pairs).
    matched_positions = is_matched.nonzero(as_tuple=True)[0]
    n_corrupt = int(len(matched_positions) * corrupt_prob)

    dino_perm = perm.clone()
    siglip_perm = perm.clone()

    if n_corrupt > 1:
        corrupt_idx = matched_positions[torch.randperm(len(matched_positions))[:n_corrupt]]

        # rotate by different offsets for dino/siglip so corrupted pairs are
        # mismatched w.r.t. vit AND w.r.t. each other (no accidental fixed points
        # since a cyclic shift of a set of unique indices has none)
        shift = torch.arange(n_corrupt)
        dino_shuffled = corrupt_idx[torch.roll(shift, shifts=1)]
        siglip_shuffled = corrupt_idx[torch.roll(shift, shifts=-1)]

        dino_perm[corrupt_idx] = perm[dino_shuffled]
        siglip_perm[corrupt_idx] = perm[siglip_shuffled]

    dino_ds = SAETrainDataset((X_dino, is_matched), dino_perm)
    siglip_ds = SAETrainDataset((X_siglip, is_matched), siglip_perm)

    assert len(vit_ds) == len(dino_ds) == len(siglip_ds)

    return [
        DataLoader(vit_ds, batch_size, num_workers=num_workers, drop_last=True),
        DataLoader(dino_ds, batch_size, num_workers=num_workers, drop_last=True),
        DataLoader(siglip_ds, batch_size, num_workers=num_workers, drop_last=True),
    ]

def get_loss_loaders(
        X_vit, X_dino, X_siglip, Y,
        DSClass,
        batch_size=1024, num_workers=4,
        match_prob=0.1,
    ):
    vit_ds = DSClass(X_vit, Y)
    
    N = len(vit_ds)
    perm = torch.randperm(N)
    vit_ds.perm = perm.clone()
    
    dino_ds = DSClass(X_dino, Y, perm.clone())
    siglip_ds = DSClass(X_siglip, Y, perm.clone())

    assert len(vit_ds) == len(dino_ds) == len(siglip_ds)

    return (
        DataLoader(vit_ds, batch_size, num_workers=num_workers, drop_last=True),
        DataLoader(dino_ds, batch_size, num_workers=num_workers, drop_last=True),
        DataLoader(siglip_ds, batch_size, num_workers=num_workers, drop_last=True),
    )

def get_scr_loaders(
        X_vit, X_dino, X_siglip,
        Y1, Y2,
        DSClass,
        batch_size=1024, num_workers=4,
        match_prob=0.1,
    ):
    vit_ds = DSClass(X_vit, Y1, Y2)
    
    N = len(vit_ds)
    perm = torch.randperm(N)
    vit_ds.perm = perm.clone()
    
    dino_ds = DSClass(X_dino, Y1, Y2, perm.clone())
    siglip_ds = DSClass(X_siglip, Y1, Y2, perm.clone())

    assert len(vit_ds) == len(dino_ds) == len(siglip_ds)

    return (
        DataLoader(vit_ds, batch_size, num_workers=num_workers, drop_last=True),
        DataLoader(dino_ds, batch_size, num_workers=num_workers, drop_last=True),
        DataLoader(siglip_ds, batch_size, num_workers=num_workers, drop_last=True),
    )

@torch.no_grad()
def get_SAE_energy(sae, loader, N_max=100_000):
    # E = sqrt(E_x [ x^2 ])
    # Additionally compute R2 :
    # R2 = 1 - E_x [ (x - x_hat)^2 ] / E_x [ x^2 ]
    E = 0.0
    running_sum = 0.0 # divide by N for running mean, shape : (d_model,)
    TSS = 0.0 # total sum of squares, shape : scalar
    RSS = 0.0 # residual sum of squares, shape : scalar
    N = 0
    r2 = 0.0
    for batch, _ in tqdm(loader):
        x = batch.to(sae.device) # shape : (b, d_model)
        _, z, x_hat = sae(x) # z shape : (b, n_atoms)
        E += (z ** 2).sum(dim=0) # E shape : (n_atoms,)
        N += z.shape[0]
        if N >= N_max:
            break
        
        r2 += r2_score(x, x_hat) * z.shape[0] # accumulate the sum of r2 scores weighted by batch size
        
        # print(f"Local R2 : {1 - (RSS / TSS)} after {N} tokens")
        
    E = (E / N) ** 0.5
    R2 = r2 / N
    print(f"R2 reconstruction score: {R2}")
    return E, R2

@torch.no_grad()
def get_cycle_R2_matrix(saes, loaders, N_max=100_000):
    I = len(saes)
    R2_matrix = torch.zeros(I, I)
    for i in range(I):
        for j in range(I):
            loader = loaders[i]
            E_i = saes[i].encode
            E_j = saes[j].encode
            D_i = saes[i].decode
            D_j = saes[j].decode
            r2 = 0.0
            N = 0
            for x, _ in tqdm(loader):
                x = x.to(saes[0].device)
                x_hat = D_i(E_j(D_j(E_i(x)[1]))[1])
                r2 += r2_score(x, x_hat) * x.shape[0] # accumulate the sum of r2 scores weighted by batch size
                N += x.shape[0]
                if N >= N_max:
                    break
            R2_matrix[i, j] = r2 / N
    return R2_matrix

base_lr = 5e-4
base_bs = 1024

bs = 1024
lr = base_lr * bs / base_bs

N_tokens = 50_000_000
num_epochs = N_tokens // (1_281_000)

# hyperparameters
hyperparams_0 = {
    "learning_rate": lr,
    "batch_size": bs,
    "num_epochs": num_epochs,
    "N_tokens": N_tokens,
    "chat_format": "description",
    "alpha_tr": 1e-9,
    "alpha_tr_dist": 1e-9,
    "alpha_cont": 1e-9,
    "alpha_cont_dist": 1e-9,
    "alpha_IsoE": 1e-9,
    "alpha_dcy": 1.0,
    "alpha_cy": 1e-9,
    "archi": "batchtopk",
    "d_model": d_model,
    "expansion_factor": 8,
    "L0": d_model//20,
    "seed": 45,
    "shared_init": False,
    "shared_weights": False,
    "prop_matched": 1.0,
    "prop_corrupt": 0.0,
}

hyperparams_USAE = hyperparams_0.copy()
hyperparams_USAE["alpha_tr"] = 2.0

hyperparams_cySAE = hyperparams_0.copy()
hyperparams_cySAE["alpha_cy"] = 1e-1

hyperparams_USAE_1 = hyperparams_0.copy()
hyperparams_USAE_1["alpha_tr"] = 1e-0

hyperparams_cross = hyperparams_0.copy()
hyperparams_cross["alpha_cont"] = 1e-1

hyperparams_U2SAE = hyperparams_0.copy()
hyperparams_U2SAE["alpha_tr"] = 1e-0
hyperparams_U2SAE["alpha_cont"] = 1e-1

hyperparams_U2SAE_cy = hyperparams_0.copy()
hyperparams_U2SAE_cy["alpha_cy"] = 1e-1
hyperparams_U2SAE_cy["alpha_tr"] = 1e-0
hyperparams_U2SAE_cy["alpha_cont"] = 1e-1

hyperparams_USAE_dist = hyperparams_0.copy()
hyperparams_USAE_dist["alpha_tr_dist"] = 1e+3

hyperparams_cross_dist = hyperparams_0.copy()
hyperparams_cross_dist["alpha_cont_dist"] = 1e+3

hyperparams_U2SAE_dist = hyperparams_0.copy()
hyperparams_U2SAE_dist["alpha_tr_dist"] = 1e+3
hyperparams_U2SAE_dist["alpha_cont_dist"] = 1e+3

hyperparams_U2SAE_dist_cy = hyperparams_0.copy()
hyperparams_U2SAE_dist_cy["alpha_cy"] = 1e-1
hyperparams_U2SAE_dist_cy["alpha_tr_dist"] = 1e+3
hyperparams_U2SAE_dist_cy["alpha_cont_dist"] = 1e+3

hyperparams_U3SAE_p0001 = hyperparams_0.copy()
hyperparams_U3SAE_p0001["alpha_tr"] = 1e-0
hyperparams_U3SAE_p0001["alpha_cont"] = 1e-1
hyperparams_U3SAE_p0001["alpha_tr_dist"] = 1e+3
hyperparams_U3SAE_p0001["alpha_cont_dist"] = 1e+3
hyperparams_U3SAE_p0001["prop_matched"] = 0.001

hyperparams_U3SAE_p001 = hyperparams_0.copy()
hyperparams_U3SAE_p001["alpha_tr"] = 1e-0
hyperparams_U3SAE_p001["alpha_cont"] = 1e-1
hyperparams_U3SAE_p001["alpha_tr_dist"] = 1e+3
hyperparams_U3SAE_p001["alpha_cont_dist"] = 1e+3
hyperparams_U3SAE_p001["prop_matched"] = 0.01

hyperparams_U3SAE_p01 = hyperparams_0.copy()
hyperparams_U3SAE_p01["alpha_tr"] = 1e-0
hyperparams_U3SAE_p01["alpha_cont"] = 1e-1
hyperparams_U3SAE_p01["alpha_tr_dist"] = 1e+3
hyperparams_U3SAE_p01["alpha_cont_dist"] = 1e+3
hyperparams_U3SAE_p01["prop_matched"] = 0.1

hyperparams_U3SAE_p1 = hyperparams_0.copy()
hyperparams_U3SAE_p1["alpha_tr"] = 1e-0
hyperparams_U3SAE_p1["alpha_cont"] = 1e-1
hyperparams_U3SAE_p1["alpha_tr_dist"] = 1e+3
hyperparams_U3SAE_p1["alpha_cont_dist"] = 1e+3
hyperparams_U3SAE_p1["prop_matched"] = 1.0

hyperparams_U2SAE_p0001 = hyperparams_0.copy()
hyperparams_U2SAE_p0001["alpha_tr"] = 1e-0
hyperparams_U2SAE_p0001["alpha_cont"] = 1e-1
hyperparams_U2SAE_p0001["alpha_tr_dist"] = 1e-9
hyperparams_U2SAE_p0001["alpha_cont_dist"] = 1e-9
hyperparams_U2SAE_p0001["prop_matched"] = 0.001

hyperparams_U2SAE_p001 = hyperparams_0.copy()
hyperparams_U2SAE_p001["alpha_tr"] = 1e-0
hyperparams_U2SAE_p001["alpha_cont"] = 1e-1
hyperparams_U2SAE_p001["alpha_tr_dist"] = 1e-9
hyperparams_U2SAE_p001["alpha_cont_dist"] = 1e-9
hyperparams_U2SAE_p001["prop_matched"] = 0.01

hyperparams_U2SAE_p01 = hyperparams_0.copy()
hyperparams_U2SAE_p01["alpha_tr"] = 1e-0
hyperparams_U2SAE_p01["alpha_cont"] = 1e-1
hyperparams_U2SAE_p01["alpha_tr_dist"] = 1e-9
hyperparams_U2SAE_p01["alpha_cont_dist"] = 1e-9
hyperparams_U2SAE_p01["prop_matched"] = 0.1

hyperparams_U2SAE_p1 = hyperparams_0.copy()
hyperparams_U2SAE_p1["alpha_tr"] = 1e-0
hyperparams_U2SAE_p1["alpha_cont"] = 1e-1
hyperparams_U2SAE_p1["alpha_tr_dist"] = 1e-9
hyperparams_U2SAE_p1["alpha_cont_dist"] = 1e-9
hyperparams_U2SAE_p1["prop_matched"] = 1.0

run_names = ["vanilla",
             "USAE", "cySAE", "USAE_1", "crosscoder", "U2SAE", "cyU2SAE",
             "USAE_dist", "crosscoder_dist", "U2SAE_dist", "cyU2SAE_dist",
             "U2SAE p=0.001", "U2SAE p=0.01", "U2SAE p=0.1", "U2SAE p=1.0",
             "U3SAE p=0.001", "U3SAE p=0.01", "U3SAE p=0.1", "U3SAE p=1.0",
            ]

hparams = [
    hyperparams_0,
    hyperparams_USAE, hyperparams_cySAE, hyperparams_USAE_1, hyperparams_cross, hyperparams_U2SAE, hyperparams_U2SAE_cy,
    hyperparams_USAE_dist, hyperparams_cross_dist, hyperparams_U2SAE_dist, hyperparams_U2SAE_dist_cy,
    hyperparams_U2SAE_p0001, hyperparams_U2SAE_p001, hyperparams_U2SAE_p01, hyperparams_U2SAE_p1,
    hyperparams_U3SAE_p0001, hyperparams_U3SAE_p001, hyperparams_U3SAE_p01, hyperparams_U3SAE_p1,
]

timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

out_dir = "outputs"
os.makedirs(out_dir, exist_ok=True)
txt_path = os.path.join(out_dir, f"bench_{timestamp}.txt")

r2s = {}
data = {}

indices = [16]
for hyperparams, run_name in zip([hparams[i] for i in indices], [run_names[i] for i in indices]):
    loss = SAE_loss(
        alpha_tr=hyperparams["alpha_tr"],
        alpha_tr_dist=hyperparams["alpha_tr_dist"],
        alpha_cont=hyperparams["alpha_cont"],
        alpha_cont_dist=hyperparams["alpha_cont_dist"],
        alpha_IsoE=hyperparams["alpha_IsoE"],
        alpha_cy=hyperparams["alpha_cy"],
        alpha_dcy=hyperparams["alpha_dcy"],
    )

    project_name = "cycle_SAE"
    group_name = "vision_archived"
    TRAIN=True
    run = wandb.init(
        project=project_name,
        name=run_name,
        entity="serrelab",
        group=group_name,
    ) if TRAIN else None

    if run is not None:
        wandb.config.update(hyperparams)

    print("loading feature tensors from disk...")
    loaders = get_SAE_train_loaders(
        X_vit=X_vit_train,
        X_dino=X_dino_train,
        X_siglip=X_siglip_train,
        batch_size=hyperparams["batch_size"], num_workers=6,
        match_prob=hyperparams["prop_matched"]
    )
    print(" Done.")

    def _this_is_to_make_a_context_deleted_upon_exit():
        if TRAIN:
            saes, _, _ = _train_cycle_isoE(loss=loss, train_loaders=loaders,
                model_name=project_name + "/" + group_name, d_model=d_model,
                archi=hyperparams["archi"],
                expansion_factor=hyperparams["expansion_factor"],
                top_k=hyperparams["L0"],
                lr=hyperparams["learning_rate"],
                epochs=hyperparams["num_epochs"],
                N_tokens=hyperparams["N_tokens"],
                batch_size=hyperparams["batch_size"],
                dataset_name=f"imagenet_{run_name}",
                device=device, run=run,
                shared_init=hyperparams["shared_init"],
                shared_weights=hyperparams["shared_weights"],
            )
        else:
            # extract the datetime from the list of available checkpoints for the run_name of interest
            checkpoint_dir = f"/oscar/data/tserre/Users/gdhimola/MultimodalGeometry/checkpoints/cycle_SAE/{group_name}/"
            files = os.listdir(checkpoint_dir)

            def matches_run(f, run_name):
                parts = f.split("_")
                run_parts = run_name.split("_")
                return parts[1:1+len(run_parts)] == run_parts and "cycleisoE" in f

            run_files = [f for f in files if matches_run(f, run_name)]
            assert len(run_files) == 1, f"Expected exactly one checkpoint file for run {run_name}, but found {len(run_files)}: {run_files}"
            file_name = run_files[0]
            date_time_str = file_name.split("cycleisoE_")[1].split(".pt")[0]
            
            checkpoint_path = f"/oscar/data/tserre/Users/gdhimola/MultimodalGeometry/checkpoints/cycle_SAE/{group_name}/imagenet_{run_name}_batchtopk_8_L0_38_cycleisoE_{date_time_str}.pt"
            checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'), weights_only=False)
            
            saes = []
            for i in range(len(loaders)):
                sae_state_dict = checkpoint['model_state_dict'][i] # adjust index if multiple SAEs were trained
                sae = overcomplete.sae.BatchTopKSAE(d_model, nb_concepts=d_model * hyperparams["expansion_factor"], top_k=hyperparams["L0"], device=device)
                sae.load_state_dict(sae_state_dict)
                sae.to(device)
                sae.eval()
                saes.append(sae)
        
        sae_vit, vit_loader = saes[0].eval(), loaders[0]
        sae_dino, dino_loader = saes[1].eval(), loaders[1]
        sae_siglip, siglip_loader = saes[2].eval(), loaders[2]
        
        E_vit, R2_vit = get_SAE_energy(sae_vit, vit_loader)
        E_dino, R2_dino = get_SAE_energy(sae_dino, dino_loader)
        E_siglip, R2_siglip = get_SAE_energy(sae_siglip, siglip_loader)
        print(f"Final R2 scores: VIT SAE: {R2_vit}, DINO SAE: {R2_dino}, SIGLIP SAE: {R2_siglip}")
        print("\n")
        
        data[run_name] = (E_vit.cpu(), E_dino.cpu(), E_siglip.cpu())
        r2s[run_name] = (R2_vit, R2_dino, R2_siglip)

        # ----------
        # Gather Loader
        # ----------
        
        vit_imagenet_train_loader, dino_imagenet_train_loader, siglip_imagenet_train_loader = get_loss_loaders(
            X_vit_train, X_dino_train, X_siglip_train, train_labels, ImageNetDataset
        )
        vit_imagenet_val_loader, dino_imagenet_val_loader, siglip_imagenet_val_loader = get_loss_loaders(
            X_vit_val, X_dino_val, X_siglip_val, val_labels, ImageNetDataset
        )
        vit_coco_val_loader, dino_coco_val_loader, siglip_coco_val_loader = get_loss_loaders(
            X_vit_coco_val, X_dino_coco_val, X_siglip_coco_val, X_siglip_coco_val_txt, CocoDataset
        )
        
        loss_1 = partial(loss_multiclass, epochs=5, lr=5e-4, verbose=False, warmup_steps=2000)
        loaders_and_losses = [
            [((vit_imagenet_train_loader, vit_imagenet_train_loader), loss_1), ((vit_imagenet_train_loader, dino_imagenet_train_loader), loss_1), ((vit_coco_val_loader, siglip_coco_val_loader), loss_siglip_for_vision)],
            [((dino_imagenet_train_loader, vit_imagenet_train_loader), loss_1), ((dino_imagenet_train_loader, dino_imagenet_train_loader), loss_1), ((dino_coco_val_loader, siglip_coco_val_loader), loss_siglip_for_vision)],
            [((siglip_imagenet_train_loader, vit_imagenet_train_loader), loss_1), ((siglip_imagenet_train_loader, dino_imagenet_train_loader), loss_1), ((siglip_coco_val_loader, siglip_coco_val_loader), loss_siglip_for_vision)],
        ]
        
        train_loaders = [vit_imagenet_train_loader, dino_imagenet_train_loader, siglip_imagenet_train_loader]
        val_loaders = [vit_imagenet_val_loader, dino_imagenet_val_loader, siglip_imagenet_val_loader]
        
        retain_loaders = None
        forget_loaders = get_loss_loaders(X_vit_ca_train, X_dino_ca_train, X_siglip_ca_train, Y_ca_train, ImageNetDataset, batch_size=256)
        utility_loaders = train_loaders
        
        unbalanced_train_loaders = get_scr_loaders(X_vit_wb_train, X_dino_wb_train, X_siglip_wb_train, y_train, place_train, WaterbirdsDataset)
        balanced_train_loaders = get_scr_loaders(X_vit_wb_test, X_dino_wb_test, X_siglip_wb_test, y_test, place_test, WaterbirdsDataset)
        test_loaders = get_scr_loaders(X_vit_wb_test, X_dino_wb_test, X_siglip_wb_test, y_test, place_test, WaterbirdsDataset)

        # ----------
        # Sparse Reconstruction
        # ----------

        R2_matrix = get_translation_R2_matrix(saes, loaders, crosscoder=False)
        print(f"R2 translation matrix for run {run_name}:\n{R2_matrix}")
        
        R2_cycle_matrix = get_cycle_R2_matrix(saes, loaders)
        print(f"R2 cycle matrix:\n{R2_cycle_matrix}")

        Faith_matrix = get_translation_Faith_matrix(saes, loaders_and_losses, crosscoder=False)
        print(f"Faith matrix:\n{Faith_matrix}")

        # ----------
        # Sparse Detection
        # ----------

        sparse_probe_matrix_latent = get_sparse_probing_translation_score(saes, train_loaders, val_loaders, mode="latent", crosscoder=False)
        print(f"Sparse Probe matrix (latent):\n{sparse_probe_matrix_latent}")
        
        sparse_probe_matrix_concept = get_sparse_probing_translation_score(saes, train_loaders, val_loaders, mode="concept", crosscoder=False)
        print(f"Sparse Probe matrix (concept):\n{sparse_probe_matrix_concept}")

        # ----------
        # Sparse Disentanglement
        # ----------

        unlearning_matrix_latent = get_unlearning_translation(saes, retain_loaders, forget_loaders, utility_loaders, mode="latent", crosscoder=False)
        print(f"Unlearning matrix (latent):\n{unlearning_matrix_latent}")
        
        # scr_matrix_latent = get_scr_translation(saes, unbalanced_train_loaders, balanced_train_loaders, test_loaders, mode="latent", crosscoder=False)
        # print(f"SCR matrix (latent):\n{scr_matrix_latent}")

        tpp_matrix_latent = get_tpp_translation(saes, train_loaders, val_loaders, mode="latent", crosscoder=False)
        print(f"TPP matrix (latent):\n{tpp_matrix_latent}")

        unlearning_matrix_concept = get_unlearning_translation(saes, retain_loaders, forget_loaders, utility_loaders, mode="concept", crosscoder=False)
        print(f"Unlearning matrix (concept):\n{unlearning_matrix_concept}")
        
        # scr_matrix_concept = get_scr_translation(saes, unbalanced_train_loaders, balanced_train_loaders, test_loaders, mode="concept", crosscoder=False)
        # print(f"SCR matrix (concept):\n{scr_matrix_concept}")

        tpp_matrix_concept = get_tpp_translation(saes, train_loaders, val_loaders, mode="concept", crosscoder=False)
        print(f"TPP matrix (concept):\n{tpp_matrix_concept}")

        with open(txt_path, "a") as f:
            f.write("\n" + "="*60 + "\n")
            f.write(f"Run {run_name}\n\n")
            f.write("\n" + "="*60 + "\n")
                    
            f.write("R2 translation matrix:\n")
            np.savetxt(f, R2_matrix.cpu().detach().numpy(), fmt="%.6f")
            f.write("\n")

            f.write("R2 cycle matrix:\n")
            np.savetxt(f, R2_cycle_matrix.cpu().detach().numpy(), fmt="%.6f")
            f.write("\n")

            f.write("Faith matrix:\n")
            np.savetxt(f, Faith_matrix.cpu().detach().numpy(), fmt="%.6f")
            f.write("\n")

            # f.write("Probe Recovered matrix:\n")
            # np.savetxt(f, probe_recovered_matrix.cpu().detach().numpy(), fmt="%.6f")
            # f.write("\n")

            f.write("Sparse Probe matrix (latent):\n")
            np.savetxt(f, sparse_probe_matrix_latent.cpu().detach().numpy(), fmt="%.6f")
            f.write("\n")

            f.write("Sparse Probe matrix (concept):\n")
            np.savetxt(f, sparse_probe_matrix_concept.cpu().detach().numpy(), fmt="%.6f")
            f.write("\n")

            f.write("Unlearning matrix (latent):\n")
            np.savetxt(f, unlearning_matrix_latent.cpu().detach().numpy(), fmt="%.6f")
            f.write("\n")
            
            # f.write("SCR matrix (latent):\n")
            # np.savetxt(f, scr_matrix_latent.cpu().detach().numpy(), fmt="%.6f")
            # f.write("\n")

            f.write("TPP matrix (latent):\n")
            np.savetxt(f, tpp_matrix_latent.cpu().detach().numpy(), fmt="%.6f")
            f.write("\n")
    
            f.write("Unlearning matrix (concept):\n")
            np.savetxt(f, unlearning_matrix_concept.cpu().detach().numpy(), fmt="%.6f")
            f.write("\n")
            
            # f.write("SCR matrix (concept):\n")
            # np.savetxt(f, scr_matrix_concept.cpu().detach().numpy(), fmt="%.6f")
            # f.write("\n")

            f.write("TPP matrix (concept):\n")
            np.savetxt(f, tpp_matrix_concept.cpu().detach().numpy(), fmt="%.6f")
            f.write("\n")
    
    _this_is_to_make_a_context_deleted_upon_exit()
    for l in loaders : del l
    del loaders
    free()
    
    if TRAIN:
        run.finish()


print("All runs finished. Saving results...")
print(f"R2 scores: {r2s}")
print(f"Energy norms: {data}")
result_path = os.path.join(out_dir, f"results_{timestamp}.pkl")
with open(result_path, "wb") as f:
    pickle.dump({"r2s": r2s, "data": data}, f)