# train a joint SAE on dinov2 and roberta towers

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

from src.utils import SAE_loss, _train_cycle_isoE, get_laion
from src.SAEBench_utils import loss_multiclass, loss_siglip_for_vision, loss_CLIP_for_multimodal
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

# imagenet (for zero-shot classification accuracy)
# images :
imagenet_val_path = "/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/imagenet_features/val/dinov2_large.pt"
X_imagenet_val = torch.load(imagenet_val_path, map_location="cpu")

# labels :
try:
    Y_imagenet = torch.load("/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/imagenet_features/val/labels.pt", map_location="cpu")
except FileNotFoundError:
    _dataset = ImageFolder("/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_video_imagenet/mae/data/imagenet/val")
    Y_imagenet = torch.tensor(_dataset.targets)   # shape (N,)
    torch.save(Y_imagenet, "/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/imagenet_features/val/labels.pt")

label2embed = torch.load("/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/imagenet_features/roberta_labels.pt", map_location="cpu")

# # coco (for SAE training)
# # images :
# coco_train_img_path = "/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/coco_features/train/dinov2_img.pt"
# # coco_val_img_path = "/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/coco_features/val/dinov2_img.pt"

# # captions :
# coco_train_txt_path = "/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/coco_features/train/roberta_txt.pt"
# # coco_val_txt_path = "/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/coco_features/val/roberta_txt.pt"

# X_coco_train_img = torch.load(coco_train_img_path, map_location="cpu")
# X_coco_train_txt = torch.load(coco_train_txt_path, map_location="cpu")
# # X_coco_val_img = torch.load(coco_val_img_path, map_location="cpu")
# # X_coco_val_txt = torch.load(coco_val_txt_path, map_location="cpu")

# laion6m (for SAE training)
from glob import glob
p = 0.001

def load_sharded_pt(pattern, device="cpu"):
    paths = sorted(glob(pattern))  # ensures 00000 - 00354 order
    tensors = [torch.load(p, map_location=device) for p in tqdm(paths)]
    return torch.cat(tensors, dim=0)

# captions
txt_pattern = "/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/laion6m_features/train/roberta_txt_*.pt"
X_laion6m_train_txt = load_sharded_pt(txt_pattern)

# images
img_pattern = "/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/laion6m_features/train/dinov2_img_*.pt"
X_laion6m_train_img = load_sharded_pt(img_pattern)

print(X_laion6m_train_img.shape, X_laion6m_train_txt.shape, flush=True)

N_laion = X_laion6m_train_img.shape[0]
perm_laion = torch.randperm(N_laion)[:int(N_laion*p)]
X_laion6m_train_txt = X_laion6m_train_txt[perm_laion]
X_laion6m_train_img = X_laion6m_train_img[perm_laion]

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
        X_img, X_txt,
        batch_size=1024, num_workers=4,
        match_prob=0.1,
    ):
    img_ds = SAETrainDataset(X_img)
    
    N = len(img_ds)
    perm = torch.randperm(N)
    perm2 = torch.randperm(N)
    is_matched = torch.zeros(N, dtype=torch.bool)
    is_matched[perm2[:int(N*match_prob)]] = True

    img_ds.perm = perm.clone()
    img_ds.is_matched = is_matched
    txt_ds = SAETrainDataset((X_txt, is_matched), perm.clone())

    assert len(img_ds) == len(txt_ds)

    return (
        DataLoader(img_ds, batch_size, num_workers=num_workers, drop_last=True),
        DataLoader(txt_ds, batch_size, num_workers=num_workers, drop_last=True),
    )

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
def get_cycle_R2_matrix(saes, loaders, N_max=20_000):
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

@torch.no_grad()
def get_zero_shot_latent(sae_img, sae_txt, imagenet_loader, label2embed, device):
    E_img, E_txt = sae_img.encode, sae_txt.encode
    D_img, D_txt = sae_img.decode, sae_txt.decode
    result = torch.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            correct = 0
            total = 0
            
            prototypes = label2embed.to(device) # shape : (num_classes, d_model)
            if i == 1:
                prototypes = E_txt(prototypes)[1] # shape : (num_classes, n_atoms)
                prototypes = D_img(prototypes) if j == 0 else D_txt(prototypes) # shape : (num_classes, d_model)
            
            for x, y in tqdm(imagenet_loader):
                x = x.to(device)
                y = y.to(device)
                
                if i == 0:
                    z = E_img(x)[1] # shape : (b, n_atoms)
                    x_hat = D_img(z) if j == 0 else D_txt(z) # shape : (b, d_model)
                
                sims = torch.matmul(x_hat, prototypes.t()) # shape : (b, num_classes)
                preds = sims.argmax(dim=1) # shape : (b,)
                correct += (preds == y).sum().item()
                total += y.shape[0]
            acc = correct / total
            result[i, j] = acc
    return result

@torch.no_grad()
def get_zero_shot_concept(sae_img, sae_txt, imagenet_loader, label2embed, device):
    E_img, E_txt = sae_img.encode, sae_txt.encode
            
    correct = 0
    total = 0
    
    prototypes = label2embed.to(device) # shape : (num_classes, d_model)
    prototypes = E_txt(prototypes)[1] # shape : (num_classes, n_atoms)
    
    for x, y in tqdm(imagenet_loader):
        x = x.to(device)
        y = y.to(device)
        
        z = E_img(x)[1] # shape : (b, n_atoms)
        
        sims = torch.matmul(z, prototypes.t()) # shape : (b, num_classes)
        preds = sims.argmax(dim=1) # shape : (b,)
        correct += (preds == y).sum().item()
        total += y.shape[0]
    acc = correct / total
    return acc

d_model = 1024

base_lr = 5e-4
base_bs = 1024

bs = 1024
lr = base_lr * bs / base_bs

N_tokens = 60_000_000
epoch_size = int(3_000_000 * p)
num_epochs = N_tokens // (epoch_size)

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
    "alpha_dcy": 1e-9,
    "alpha_cy": 1e-9,
    "archi": "batchtopk",
    "d_model": d_model,
    "expansion_factor": 8,
    "L0": d_model//2,
    "seed": 45,
    "shared_init": False,
    "shared_weights": False,
    "prop_matched": 1.0,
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

hyperparams_U3SAE = hyperparams_0.copy()
hyperparams_U3SAE["alpha_tr"] = 1e-9
hyperparams_U3SAE["alpha_cont"] = 1e-9
hyperparams_U3SAE["alpha_tr_dist"] = 1e-9
hyperparams_U3SAE["alpha_cont_dist"] = 1e-9
hyperparams_U3SAE["prop_matched"] = 1.0

hyperparams_U3SAE_01 = hyperparams_0.copy()
hyperparams_U3SAE_01["alpha_tr"] = 1e-0
hyperparams_U3SAE_01["alpha_cont"] = 1e-1
hyperparams_U3SAE_01["alpha_tr_dist"] = 1e+3
hyperparams_U3SAE_01["alpha_cont_dist"] = 1e+3
hyperparams_U3SAE_01["prop_matched"] = 0.1

hyperparams_U3SAE_001 = hyperparams_0.copy()
hyperparams_U3SAE_001["alpha_tr"] = 1e-0
hyperparams_U3SAE_001["alpha_cont"] = 1e-1
hyperparams_U3SAE_001["alpha_tr_dist"] = 1e+3
hyperparams_U3SAE_001["alpha_cont_dist"] = 1e+3
hyperparams_U3SAE_001["prop_matched"] = 0.01

hyperparams_U3SAE_0001 = hyperparams_0.copy()
hyperparams_U3SAE_0001["alpha_tr"] = 1e-0
hyperparams_U3SAE_0001["alpha_cont"] = 1e-1
hyperparams_U3SAE_0001["alpha_tr_dist"] = 1e+3
hyperparams_U3SAE_0001["alpha_cont_dist"] = 1e+3
hyperparams_U3SAE_0001["prop_matched"] = 0.001

hyperparams_U3SAE_00001 = hyperparams_0.copy()
hyperparams_U3SAE_00001["alpha_tr"] = 1e-0
hyperparams_U3SAE_00001["alpha_cont"] = 1e-1
hyperparams_U3SAE_00001["alpha_tr_dist"] = 1e+3
hyperparams_U3SAE_00001["alpha_cont_dist"] = 1e+3
hyperparams_U3SAE_00001["prop_matched"] = 0.0001

r2s = {}
data = {}

run_names = ["vanilla",
             "USAE", "cySAE", "USAE_1", "crosscoder", "U2SAE", "cyU2SAE",
             "USAE_dist", "crosscoder_dist", "U2SAE_dist", "cyU2SAE_dist",
             "U3SAE p=1.0", "U3SAE p=0.1", "U3SAE p=0.01", "U3SAE p=0.001", "U3SAE p=0.0001"
            ]

hparams = [
    hyperparams_0,
    hyperparams_USAE, hyperparams_cySAE, hyperparams_USAE_1, hyperparams_cross, hyperparams_U2SAE, hyperparams_U2SAE_cy,
    hyperparams_USAE_dist, hyperparams_cross_dist, hyperparams_U2SAE_dist, hyperparams_U2SAE_dist_cy,
    hyperparams_U3SAE, hyperparams_U3SAE_01, hyperparams_U3SAE_001, hyperparams_U3SAE_0001, hyperparams_U3SAE_00001
]

timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

out_dir = "outputs"
os.makedirs(out_dir, exist_ok=True)
txt_path = os.path.join(out_dir, f"bench_{timestamp}.txt")

# subset = [0, 5, 9, 11, 12, 13, 14, 15]
subset = [11]

for hyperparams, run_name in zip([hparams[i] for i in subset[:]], [run_names[i] for i in subset[:]]):
    loss = SAE_loss(
        alpha_tr=hyperparams["alpha_tr"],
        alpha_tr_dist=hyperparams["alpha_tr_dist"],
        alpha_cont=hyperparams["alpha_cont"],
        alpha_cont_dist=hyperparams["alpha_cont_dist"],
        alpha_IsoE=hyperparams["alpha_IsoE"],
        alpha_cy=hyperparams["alpha_cy"],
        alpha_dcy=hyperparams["alpha_dcy"],
    )

    os.environ["WANDB_MODE"] = "offline"
    project_name = "cycle_SAE"
    group_name = "DinoCLIP"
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
        X_laion6m_train_img, X_laion6m_train_txt,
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
            checkpoint_dir = f"/oscar/data/tserre/Users/gdhimola/MultimodalGeometry/checkpoints/{project_name}/{group_name}/"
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
                sae = overcomplete.sae.BatchTopKSAE(d_model, nb_concepts=int(d_model * hyperparams["expansion_factor"]), top_k=hyperparams["L0"], device=device)
                sae.load_state_dict(sae_state_dict)
                sae.to(device)
                sae.eval()
                saes.append(sae)
        
        sae_img, img_loader = saes[0].eval(), loaders[0]
        sae_txt, txt_loader = saes[1].eval(), loaders[1]
        
        E_img, R2_img = get_SAE_energy(sae_img, img_loader)
        E_txt, R2_txt = get_SAE_energy(sae_txt, txt_loader)
        print(f"Final R2 scores: IMG SAE: {R2_img}, TXT SAE: {R2_txt}")
        print("\n")
        
        data[run_name] = (E_img.cpu(), E_txt.cpu())
        r2s[run_name] = (R2_img, R2_txt)

        # ----------
        # Gather Loader
        # ----------
        
        # ----------
        # Sparse Reconstruction
        # ----------

        R2_matrix = get_translation_R2_matrix(saes, loaders)
        print(f"R2 translation matrix for run {run_name}:\n{R2_matrix}")
        
        R2_cycle_matrix = get_cycle_R2_matrix(saes, loaders)
        print(f"R2 cycle matrix:\n{R2_cycle_matrix}")

        # zero shot in latent space
        # X_img @ label2embed.T for imagenet classification
        # index i, j : i is translated to j. Diagonal should have random accuracy, off-diagonal should be good
        imagenet_loader = get_loss_loaders(X_imagenet_val, X_imagenet_val, X_imagenet_val, Y_imagenet, ImageNetDataset, batch_size=1024, num_workers=4)[0]
        zero_shot_matrix = get_zero_shot_latent(sae_img, sae_txt, imagenet_loader, label2embed, device)
        print(f"Zero-shot translation matrix for run {run_name}:\n{zero_shot_matrix}")
        
        # zero-shot in concept space
        # E_img(X_img) @ E_txt(label2embed).T for imagenet classification
        zero_shot_concept = get_zero_shot_concept(sae_img, sae_txt, imagenet_loader, label2embed, device)
        print(f"Zero-shot concept consistency for run {run_name}:\n{zero_shot_concept}")
    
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