import os, gc, sys, itertools

PROJECT_ROOT = "/oscar/data/tserre/Users/gdhimola/MultimodalGeometry"
os.chdir(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

from functools import partial

import numpy as np
import torch
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Dataset

from datasets import load_dataset
from nnsight import LanguageModel


import overcomplete
from overcomplete.metrics import r2_score

from tqdm import tqdm

import pandas as pd
import pickle
from datetime import datetime

import wandb

from src.utils import SAE_loss, _train_cycle_isoE, AlignedActivationBuffer
from src.SAEBench_utils import loss_multiclass, loss_siglip_for_vision
from src.SAEBench import (
    get_translation_R2_matrix, get_translation_Faith_matrix,
    get_probing_recovered_translation_score, get_sparse_probing_translation_score,
    get_unlearning_translation, get_scr_translation, get_tpp_translation,
)

def free():
    gc.collect()
    torch.cuda.empty_cache()

def print_usage():
    import os
    import torch

    # CPU usage (%)
    try:
        import psutil
        cpu = psutil.cpu_percent(interval=0.1)
    except ImportError:
        cpu = None

    msg = []
    msg.append(f"CPU: {cpu:.1f}%" if cpu is not None else "CPU: psutil not installed")

    # GPU usage (%)
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        msg.append(
            f"torch mem: {allocated:.1f}/{reserved:.1f} GB"
        )
    else:
        msg.append("GPU: N/A")

    print(" | ".join(msg))

os.environ["TOKENIZERS_PARALLELISM"] = "false"

device = "cuda" if torch.cuda.is_available() else "cpu"

# load models

text_ds_name = "HuggingFaceFW/fineweb"
text_ds = load_dataset(text_ds_name, split="train", streaming=True)

gemma_name = "google/gemma-2-9b"
llama_name = "meta-llama/Llama-3.1-8B"

gemma = LanguageModel(gemma_name, device_map=device, dtype=torch.float16)
llama = LanguageModel(llama_name, device_map=device, dtype=torch.float16)

gemma_layer_idx = int(gemma.config.num_hidden_layers * 0.75)-1 # 42 * 0.75 = 31.5 -> layer 31
gemma_layer = gemma.model.layers[gemma_layer_idx]
llama_layer_idx = int(llama.config.num_hidden_layers * 0.75)-1 # 32 * 0.75 = 24 -> layer 24
llama_layer = llama.model.layers[llama_layer_idx]

print(f"total memory taken by gemma : {gemma.get_memory_footprint() / 1e9:.2f} GB")
print(f"total memory taken by llama : {llama.get_memory_footprint() / 1e9:.2f} GB")

# load data

STANDARDIZE = False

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

def get_SAE_train_loaders(
        X_gemma, X_llama,
        batch_size=1024, num_workers=4,
        match_prob=0.1,
    ):
    gemma_ds = SAETrainDataset(X_gemma)
    
    N = len(gemma_ds)
    perm = torch.randperm(N)
    perm2 = torch.randperm(N)
    is_matched = torch.zeros(N, dtype=torch.bool)
    is_matched[perm2[:int(N*match_prob)]] = True

    gemma_ds.perm = perm.clone()
    gemma_ds.is_matched = is_matched
    llama_ds = SAETrainDataset((X_llama, is_matched), perm.clone())

    assert len(gemma_ds) == len(llama_ds)

    return (
        DataLoader(gemma_ds, batch_size, num_workers=num_workers, drop_last=True),
        DataLoader(llama_ds, batch_size, num_workers=num_workers, drop_last=True),
    )

def load_hidden_dicts(model_a_name, model_b_name, path):
    hidden_dict_a = torch.load(os.path.join(path, f"{model_a_name}_aligned_activations.pt"), map_location="cpu")
    hidden_dict_b = torch.load(os.path.join(path, f"{model_b_name}_aligned_activations.pt"), map_location="cpu")
    return hidden_dict_a, hidden_dict_b

def make_standardization_transform(stats: dict) -> callable:
    """Build a standardization transform from buffer stats (mean/std tensors)."""
    mean = stats["mean"].cpu()
    std  = stats["std"].cpu()
    def transform(x: torch.Tensor) -> torch.Tensor:
        return (x - mean) / (std + 1e-6)
    return transform

class ActivationDataset(Dataset):
    def __init__(self, X, Y, perm=None, transform=None):
        self.x = X # list of (n_aligned_tokens, hidden_dim) tensors
        self.y = Y # list of integer labels corresponding to the keys of the dict
        self.transform = transform
        self.perm = perm
        
    def __len__(self):
        return len(self.x) if self.perm is None else len(self.perm)
    
    def __getitem__(self, idx):
        j = self.perm[idx] if self.perm is not None else idx
        x = self.x[j]
        y = self.y[j]
        if self.transform:
            x = self.transform(x)
        return x, y

def loaders_from_hidden_dicts(hidden_dict_a, hidden_dict_b, batch_size=32, num_workers=4, transforms=None):
    # hidden dict format : dict -> profession -> list of (n_aligned_tokens, hidden_dim) tensors
    # turn into list of (n_aligned_tokens, hidden_dim) tensors accompagnied by a tensor of profession labels, integers indexing the keys of the dict.
    transform_a = transforms[0] if transforms else None
    transform_b = transforms[1] if transforms else None

    data_a, data_b, labels = [], [], []
    for i, key in enumerate(hidden_dict_a.keys()):
        data_a.extend(hidden_dict_a[key])
        data_b.extend(hidden_dict_b[key])
        labels.extend([i] * len(hidden_dict_a[key]))
    labels = torch.tensor(labels)
        
    N = len(data_a)
    perm = torch.randperm(N)
    
    ds_a = ActivationDataset(data_a, labels, perm=perm.clone(), transform=transform_a)
    ds_b = ActivationDataset(data_b, labels, perm=perm.clone(), transform=transform_b)
    
    def collate_fn(batch):
        # batch is a list of (x, y) tuples
        xs, ys = zip(*batch)
        lengths = torch.tensor([x.size(0) for x in xs]) # shape (batch_size,)
        mask = torch.arange(lengths.max())[None, :] < lengths[:, None] # shape (batch_size, max_seq_len) - padding is on the right
        xs = torch.nn.utils.rnn.pad_sequence(xs, batch_first=True) # shape (batch_size, max_seq_len, hidden_dim)
        ys = torch.tensor(ys) # shape (batch_size,)
        return xs, ys, mask
    
    return (
        DataLoader(ds_a, batch_size, num_workers=num_workers, drop_last=True, collate_fn=collate_fn),
        DataLoader(ds_b, batch_size, num_workers=num_workers, drop_last=True, collate_fn=collate_fn),
    )


d_submodule = [gemma.config.hidden_size, llama.config.hidden_size]
buffer = AlignedActivationBuffer(
    data = iter(text_ds["text"]),
    models = [gemma, llama],
    submodules = [gemma_layer, llama_layer],
    d_submodule=d_submodule,
    n_ctxs=10**3, ctx_len=2**9,
    refresh_batch_size=128, out_batch_size=1024,
    z_score=5, running_standardization=True,
)

@torch.no_grad()
def get_cycle_R2_matrix(saes, loaders, N_max=100_000):
    I = len(saes)
    R2_matrix = torch.zeros(I, I)
    for i in tqdm(range(I)):
        for j in tqdm(range(I)):
            loader = loaders[i]
            E_i = saes[i].encode
            E_j = saes[j].encode
            D_i = saes[i].decode
            D_j = saes[j].decode
            r2 = 0.0
            N = 0
            for x, _ in loader:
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
num_epochs = 1

# hyperparameters
d_model = min(d_submodule)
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
}

hyperparams_cySAE = hyperparams_0.copy()
hyperparams_cySAE["alpha_cy"] = 1e-1

hyperparams_USAE = hyperparams_0.copy()
hyperparams_USAE["alpha_tr"] = 1e-0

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

run_names = ["vanilla",
             "USAE", "cySAE", "crosscoder", "U2SAE", "cyU2SAE",
             "USAE_dist", "crosscoder_dist", "U2SAE_dist", "cyU2SAE_dist",
             "U2SAE p=0.001", "U2SAE p=0.01", "U2SAE p=0.1", "U2SAE p=1.0",
             "U3SAE p=0.001", "U3SAE p=0.01", "U3SAE p=0.1", "U3SAE p=1.0",
            ]

hparams = [
    hyperparams_0,
    hyperparams_USAE, hyperparams_cySAE, hyperparams_cross, hyperparams_U2SAE, hyperparams_U2SAE_cy,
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

indices = [17]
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
    group_name = "language"
    TRAIN=True
    run = wandb.init(
        project=project_name,
        name=run_name,
        entity="serrelab",
        group=group_name,
    ) if TRAIN else None

    print("\n\nStarting run", run_name, "\n")

    if run is not None:
        wandb.config.update(hyperparams)

    def _this_is_to_make_a_context_deleted_upon_exit():
        if TRAIN:
            saes, _, _ = _train_cycle_isoE(loss=loss, train_loaders=buffer,
                model_name=project_name + "/" + group_name, d_model=d_submodule,
                archi=hyperparams["archi"],
                expansion_factor=hyperparams["expansion_factor"],
                top_k=hyperparams["L0"],
                lr=hyperparams["learning_rate"],
                epochs=hyperparams["num_epochs"],
                N_tokens=hyperparams["N_tokens"],
                batch_size=hyperparams["batch_size"],
                dataset_name=f"fineweb_{run_name}",
                device=device, run=run,
                shared_init=hyperparams["shared_init"],
                shared_weights=hyperparams["shared_weights"],
                N_models=len(d_submodule),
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
        
        # ----------
        # Gather Loader
        # ----------
        
        N_samples = 500_000
        count = 0
        X_gemma_train, X_llama_train = [], []
        for ((x_gemma, _), (x_llama, _)) in buffer:
            if count >= N_samples:
                break
            X_gemma_train.append(x_gemma.cpu())
            X_llama_train.append(x_llama.cpu())
            count += x_gemma.shape[0]
        X_gemma_train = torch.cat(X_gemma_train, dim=0)[:N_samples]
        X_llama_train = torch.cat(X_llama_train, dim=0)[:N_samples]
        
        loaders = get_SAE_train_loaders(
            X_gemma=X_gemma_train,
            X_llama=X_llama_train,
            batch_size=hyperparams["batch_size"], num_workers=6,
            match_prob=hyperparams["prop_matched"]
        )

        llm_data_root = "/files22_lrsresearch/CLPS_Serre_Lab/projects/prj_multimodal/gregoire/llm_activations"

        all_ds_names = [
            "LabHC/bias_in_bios",
            "canrager/amazon_reviews_mcauley_1and5",
            "fancyzhx/ag_news",
            "Helsinki-NLP/europarl",
        ]

        # load and concatenate hidden dicts across datasets, per model and split
        def load_all_hidden_dicts(ds_names, split, model_a_name, model_b_name, root):
            # split : "train" or "test"
            merged_a, merged_b = {}, {}
            for ds_name in ds_names:
                path = os.path.join(root, ds_name, split)
                ha, hb = load_hidden_dicts(model_a_name, model_b_name, path)
                # ha/hb : dict[label -> list of (seq_len, hidden_dim) tensors]
                # prefix label keys with ds_name to avoid collisions across datasets
                for k, v in ha.items():
                    merged_a[f"{ds_name}/{k}"] = v
                for k, v in hb.items():
                    merged_b[f"{ds_name}/{k}"] = v
            return merged_a, merged_b
        
        model_a_name = gemma_name
        model_b_name = llama_name

        stats = buffer.get_standardization_stats()  # list[dict], one per model
        
        hidden_dict_a_train, hidden_dict_b_train = load_all_hidden_dicts(
            all_ds_names, "train", model_a_name, model_b_name, llm_data_root
        )
        hidden_dict_a_test, hidden_dict_b_test = load_all_hidden_dicts(
            all_ds_names, "test", model_a_name, model_b_name, llm_data_root
        )

        # loaders_from_hidden_dicts returns (loader_a, loader_b) — one per model
        llm_train_loader_a, llm_train_loader_b = loaders_from_hidden_dicts(
            hidden_dict_a_train, hidden_dict_b_train, batch_size=1024, num_workers=4,
            transforms=[make_standardization_transform(stats[0]),
                        make_standardization_transform(stats[1])],
        )
        llm_val_loader_a, llm_val_loader_b = loaders_from_hidden_dicts(
            hidden_dict_a_test, hidden_dict_b_test, batch_size=1024, num_workers=4,
            transforms=[make_standardization_transform(stats[0]),
                        make_standardization_transform(stats[1])],
        )

        train_loaders = [llm_train_loader_a, llm_train_loader_b]
        val_loaders   = [llm_val_loader_a,   llm_val_loader_b]

        # ----------
        # Sparse Reconstruction
        # ----------

        free()
        R2_matrix = get_translation_R2_matrix(saes, loaders, crosscoder=False)
        free()
        print(f"R2 translation matrix for run {run_name}:\n{R2_matrix}")
        
        free()
        R2_cycle_matrix = get_cycle_R2_matrix(saes, loaders)
        free()
        print(f"R2 cycle matrix:\n{R2_cycle_matrix}")

        # ----------
        # Sparse Detection
        # ----------
        
        free()
        sparse_probe_matrix_latent = get_sparse_probing_translation_score(saes, train_loaders, val_loaders, mode="latent", crosscoder=False)
        free()
        print(f"Sparse Probe matrix (latent):\n{sparse_probe_matrix_latent}")
        
        free()
        sparse_probe_matrix_concept = get_sparse_probing_translation_score(saes, train_loaders, val_loaders, mode="concept", crosscoder=False)
        free()
        print(f"Sparse Probe matrix (concept):\n{sparse_probe_matrix_concept}")

        # ----------
        # Sparse Disentanglement
        # ----------
        
        # unlearning_matrix_latent = get_unlearning_translation(saes, retain_loaders, forget_loaders, utility_loaders, mode="latent", crosscoder=False)
        # print(f"Unlearning matrix (latent):\n{unlearning_matrix_latent}")
        
        # unlearning_matrix_concept = get_unlearning_translation(saes, retain_loaders, forget_loaders, utility_loaders, mode="concept", crosscoder=False)
        # print(f"Unlearning matrix (concept):\n{unlearning_matrix_concept}")
        
        free()
        tpp_matrix_latent = get_tpp_translation(saes, train_loaders, val_loaders, mode="latent", crosscoder=False)
        free()
        print(f"TPP matrix (latent):\n{tpp_matrix_latent}")

        free()
        tpp_matrix_concept = get_tpp_translation(saes, train_loaders, val_loaders, mode="concept", crosscoder=False)
        free()
        print(f"TPP matrix (concept):\n{tpp_matrix_concept}")

    _this_is_to_make_a_context_deleted_upon_exit()
    free()
    
    if TRAIN:
        run.finish()


print("All runs finished. Saving results...")
print(f"R2 scores: {r2s}")
print(f"Energy norms: {data}")
result_path = os.path.join(out_dir, f"results_{timestamp}.pkl")
with open(result_path, "wb") as f:
    pickle.dump({"r2s": r2s, "data": data}, f)