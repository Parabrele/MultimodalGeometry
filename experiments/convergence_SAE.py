import os, gc, sys

PROJECT_ROOT = "/oscar/data/tserre/Users/gdhimola/MultimodalGeometry"
os.chdir(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

from PIL import Image

import numpy as np
import torch

from transformers import AutoProcessor, LlavaForConditionalGeneration
from datasets import load_dataset

import nnsight
from nnsight import NNsight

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

##########
# Hyperparameters
##########

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--hp_idx", type=int, default=None,
                    help="Index of hyperparameter set (0..N-1). If None, run all.")
parser.add_argument("--layer", type=str, default=None,
                    help='Layer to run on: "input", 9, 19, or 29. If None, run all.')

args = parser.parse_args()

##########
# The code
##########

def free():
    gc.collect()
    torch.cuda.empty_cache()

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load the model in half-precision
model = LlavaForConditionalGeneration.from_pretrained("llava-hf/llava-1.5-7b-hf", dtype=torch.float16, device_map="auto")
model = NNsight(model)
model.eval()
processor = AutoProcessor.from_pretrained("llava-hf/llava-1.5-7b-hf")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

d_model = 4096
model_name = "test"

Z_path = '/media/data_cifs/projects/prj_multimodal/ShareGPT4V/data/'
OSCAR_path = '/cifs/data/tserre_lrs/projects/projects/prj_multimodal/ShareGPT4V/data/'

class ShareGPT4VDataset(torch.utils.data.Dataset):
    def __init__(self, path=OSCAR_path, chat_format="description"):
        if chat_format not in ["image", "description", "image-description", "description-image", "VQA"]:
            raise ValueError("chat_format must be one of ['image', 'description', 'image-description', 'description-image', 'VQA']")
        self.chat_format = chat_format
        self.dataset = load_dataset("Lin-Chen/ShareGPT4V", "ShareGPT4V-PT")['train']
        select_only_coco=False
        if select_only_coco:
            # filter to only coco images : images that contain 'coco/train2017' in their path
            self.dataset = self.dataset.filter(lambda x: 'coco/train2017' in x['image'])
        self.path = path

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        
        if self.chat_format in ["image", "image-description", "description-image", "VQA"]:
            # load the image from path
            image_path = os.path.join(self.path, item['image'])
            try:
                image = Image.open(image_path).convert("RGB")
            except Exception as e:
                return None
        
        if self.chat_format in ["description", "image-description", "description-image", "VQA"]:
            question = item['conversations'][0]['value']
            img_before = True if "<image>\n" in question else False
            question = question.replace("\n<image>", "").replace("<image>\n", "")
            description = item['conversations'][1]['value']
        
        if self.chat_format == "image":
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                    ],
                },
            ]
        elif self.chat_format == "description":
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"{description}"},
                    ],
                },
            ]
        elif self.chat_format == "image-description":
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": f"{description}"},
                    ],
                },
            ]
        elif self.chat_format == "description-image":
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"{description}"},
                        {"type": "image", "image": image},
                    ],
                },
            ]
        elif self.chat_format == "VQA":
            content = [{"type": "image", "image": image}, {"type": "text", "text": f"{question}"}]
            conversation = [
                {
                    "role": "user",
                    "content": content if img_before else content[::-1],
                }, {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": f"{description}"},
                    ],
                }
            ]
        else:
            raise ValueError(f"Invalid chat format. Must be one of ['image', 'description', 'image-description', 'description-image', 'VQA'], got {self.chat_format}")
            
        return conversation

def collate_fn(batch):
    None_mask = [conv is None for conv in batch]
    conversations = [conv for conv, m in zip(batch, None_mask) if not m]
    inputs = processor.apply_chat_template(
        conversations,
        add_generation_prompt=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=True
    )
    return inputs

@torch.no_grad()
def get_mean_cov(tokens):
    # compute mean and covariance matrix of image tokens right after the projection layer, or of text tokens just after embedding layer.
    # Can be used with any tokens of shape (N, D)
    mean = tokens.mean(dim=0)  # (D,)
    centered = tokens - mean.unsqueeze(0)  # (N, D)
    cov = centered.t() @ centered / (tokens.shape[0] - 1)  # (D, D)
    return mean, cov

class TokenBuffer:
    """
    Buffer storing tokens at layer l outputs.
    Attributes:
        tokens: Tensor of shape (N, D) where N is the number of tokens stored and D is the token dimension.
    Parameters:
        layer: Layer from which to extract tokens. One of ["input", 0, ..., L-1] where L is the number of layers in the model.
        max_size: Maximum number of tokens to store in the buffer.
        batch_size: Number of tokens to return per iteration.
        device: Device to store the tokens on.
    
    When buffer is half full, replenish it until it reaches max_size.
    """
    def __init__(self,
                 model=model, layer="input",
                 chat_format="description", select_img_only=False, select_txt_only=False,
                 max_size=int(1e6), batch_size=128, loader_batch_size=8,
                 device='cpu', filter_outliers=True,
                 white_patch=False, white_params={},
                 verbose=False,
                 seed=None,
                ):
        if layer not in ["input"] + list(range(len(model.language_model.layers))):
            raise ValueError(f"Invalid layer: {layer}. Must be one of ['input', 0, ..., {len(model.language_model.layers)-1}]")
        assert not (select_img_only and select_txt_only), "Cannot select both image and text tokens only."
        assert not (white_patch and (not white_params)), "If white_patch is True, white_params must be provided."
        
        self.model = model
        self.layer = layer
        self.select_img_only = select_img_only
        self.select_txt_only = select_txt_only
        self.max_size = max_size
        self.batch_size = batch_size
        self.tokens = torch.empty((0, model.config.text_config.hidden_size), device=device)
        self.device = device
        
        self.ds = ShareGPT4VDataset(chat_format=chat_format)
        
        self.seed = seed
        self.g = torch.Generator()
        if seed is not None:
            self.g.manual_seed(seed)
        perm = torch.randperm(len(self.ds), generator=self.g)
        sampler = torch.utils.data.SubsetRandomSampler(perm.tolist(), generator=self.g)
        
        self.loader = torch.utils.data.DataLoader(
            self.ds,
            batch_size=loader_batch_size,
            sampler=sampler,
            shuffle=False,
            num_workers=20,
            collate_fn=collate_fn,
        )
        self.stream = self._stream(self.loader)
        
        special_tokens = processor.tokenizer.special_tokens_map
        ids = {
            name: processor.tokenizer.convert_tokens_to_ids(token)
            for name, token in special_tokens.items() if name != 'image_token'
        }
        img_token_id = processor.tokenizer.convert_tokens_to_ids(special_tokens['image_token'])
        self.special_ids = list(ids.values())
        self.image_token_id = img_token_id
        
        self.white_patch = white_patch
        if white_patch:
            mean = white_params[0].to(model.device).to(model.dtype)
            U, S, Vh = torch.linalg.svd(white_params[1].to(model.device))
            cov_sqrt = (U * S.sqrt().unsqueeze(0)) @ Vh
            self.white_params = (mean, cov_sqrt.to(model.dtype))
        
        self._moving_avg_norm = None
        self._moving_std_norm = None
        self._filter_outliers = filter_outliers
        self.verbose = verbose
    
    def _stream(self, loader):
        while True:
            for batch in loader:
                yield batch
        
    def __iter__(self):
        return self
    
    def __next__(self):
        """
        Returns a batch of tokens from the buffer.
        """
        if self.tokens.shape[0] < self.max_size // 2:
            self._replenish()
        if self.tokens.shape[0] < self.batch_size:
            raise StopIteration
        batch = self.tokens[:self.batch_size]
        self.tokens = self.tokens[self.batch_size:]
        return batch

    @torch.no_grad()
    def _replenish(self):
        """
        Replenish the buffer by processing data from the dataset.
        """
        if self.verbose:
            print("Replenishing token buffer...")
        model = self.model
        pbar = tqdm(total=self.max_size, disable=not self.verbose)
        try:
            pbar.n = self.tokens.shape[0]
            pbar.refresh()
            N = self.tokens.shape[0]
            new_tokens = []
            while N < self.max_size:
                # set pbar progress to current size of tokens
                batch_input = next(self.stream)
                batch_input = {k: v.to(model.device) for k, v in batch_input.items()}
                
                input_ids = batch_input['input_ids']  # (B, T)
                mask = torch.ones_like(input_ids, device=input_ids.device, dtype=torch.bool)  # (B, T)
                for special_id in self.special_ids:
                    mask = mask & (input_ids != special_id)
                if self.select_img_only:
                    mask = mask & (input_ids == self.image_token_id)
                if self.select_txt_only:
                    img = input_ids == self.image_token_id
                    img_neighborhood = img.clone()
                    img_neighborhood[:, 1:] |= img[:, :-1] # 0 0 1 0 0 -> 0 0 1 1 0 : ignore the "''" token right after image tokens
                    img_neighborhood[:, 1:] |= img_neighborhood[:, :-1].clone() # 0 0 1 0 0 -> 0 0 1 1 0 : ignore the "\n" token right after the above "''"
                    img_neighborhood[:, :-1] |= img[:, 1:] # 0 0 1 0 0 -> 0 1 1 0 0 : ignore the "''" token right before image tokens
                    mask = mask & (~img_neighborhood)
                attn_mask = batch_input['attention_mask'] # (B, T)
                mask = mask * attn_mask.bool()
                
                NNSIGHT = True
                if NNSIGHT:
                    input_ids = batch_input['input_ids']
                    pixel_values = batch_input.get('pixel_values', None)
                    attention_mask = batch_input['attention_mask']

                    with model.trace(input_ids, pixel_values, attention_mask) as tracer:
                        if self.white_patch:
                            input = model.language_model.layers[0].input
                            mean, cov = self.white_params
                            white_input = torch.randn_like(input[mask]) @ cov.t() + mean.unsqueeze(0)
                            model.language_model.layers[0].input[mask] = white_input
                            
                        if self.layer == "input":
                            tokens = model.language_model.layers[0].input.save()
                        else:
                            tokens = model.language_model.layers[self.layer].output.save()  # shape (B, T, D)
                        tracer.stop()
                else:
                    activations = {}

                    def capture(name):
                        def hook(module, inp, out):
                            if self.layer == "input":
                                activations["qsdjlfknl qerg rahahahahaha"] = inp[0].detach()
                            else:
                                activations["qsdjlfknl qerg rahahahahaha"] = out.detach()
                        return hook
                    
                    if self.layer == "input":
                        handle = model.language_model.layers[0].register_forward_hook(capture('input'))
                    else:
                        handle = model.language_model.layers[self.layer].register_forward_hook(capture(f'layer_{self.layer}'))
                        
                    _ = model(**batch_input)
                    tokens = activations["qsdjlfknl qerg rahahahahaha"]  # shape (B, T, D)
                    handle.remove()
                    del activations
                
                B, T, D = tokens.shape
                tokens = tokens.reshape(B * T, D)
                mask = mask.reshape(B * T)
                tokens = tokens[mask]  # (N_valid, D)
                tokens = tokens.to(self.device)
                new_tokens.append(tokens.detach().clone())
                
                pbar.update(tokens.shape[0])
                pbar.refresh()
                N += tokens.shape[0]
                
                del batch_input
                del tokens
                del mask
            
            self.tokens = torch.cat([self.tokens] + new_tokens, dim=0)  # (N_total, D)
            if self.seed is None:
                self.tokens = self.tokens[torch.randperm(self.tokens.shape[0])]  # shuffle tokens
            pbar.n = self.tokens.shape[0]
            pbar.refresh()
            pbar.close()
            
            # filter outliers based on z-score of norms
            if self._filter_outliers:
                # update moving average and std of norms
                new_tokens = torch.cat(new_tokens, dim=0)
                new_norms = new_tokens.norm(dim=1)
                new_mean = new_norms.mean().item()
                new_std = new_norms.std().item()
                if self._moving_avg_norm is None:
                    self._moving_avg_norm = new_mean
                    self._moving_std_norm = new_std
                else:
                    momentum = 0.9
                    self._moving_avg_norm = momentum * self._moving_avg_norm + (1 - momentum) * new_mean
                    self._moving_std_norm = momentum * self._moving_std_norm + (1 - momentum) * new_std
                norms = self.tokens.norm(dim=1)
                z_scores = (norms - self._moving_avg_norm) / (self._moving_std_norm + 1e-8)
                mask = (z_scores > -5) & (z_scores < 5)
                if self.seed is None:
                    self.tokens = self.tokens[mask]
                else:
                    # to keep indices aligned, instead of removing outliers, we replace them with random samples from the non-outliers
                    outlier_indices = torch.where(~mask)[0]
                    non_outlier_indices = torch.where(mask)[0]
                    if non_outlier_indices.shape[0] == 0:
                        raise ValueError("All tokens are outliers. Consider disabling outlier filtering or adjusting the threshold.")
                    replace_indices = non_outlier_indices[torch.randint(0, non_outlier_indices.shape[0], (outlier_indices.shape[0],), device=self.device)]
                    self.tokens[outlier_indices] = self.tokens[replace_indices]
            #     print(f"Filtered out {mask.numel() - mask.sum().item()} outlier tokens based on norm z-score.")
            # print(f"Token buffer replenished to {self.tokens.shape[0]} tokens.")
            
            del new_tokens
            free()
        finally:
            pbar.close()
    
    def close(self):
        self.stream = None
        self.loader = None
        
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

class TokenBufferDataset(torch.utils.data.IterableDataset):
    def __init__(self, buffer: TokenBuffer):
        self.buffer = buffer

    def __iter__(self):
        yield from self.buffer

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
    for batch in tqdm(loader):
        x = batch.to(sae.device) # shape : (b, d_model)
        _, z, x_hat = sae(x) # z shape : (b, n_atoms)
        E += (z ** 2).sum(dim=0) # E shape : (n_atoms,)
        N += z.shape[0]
        if N >= N_max:
            break
        
        # for R2 computation
        # running_sum += x.sum(dim=0) # shape : (d_model,)
        batch_mean = x.mean(dim=0)
        TSS += ((x - batch_mean.unsqueeze(0)) ** 2).sum().item() # scalar
        RSS += ((x - x_hat) ** 2).sum().item() # scalar
        
        # print(f"Local R2 : {1 - (RSS / TSS)} after {N} tokens")
        
    E = (E / N) ** 0.5
    R2 = 1 - (RSS / TSS)
    print(f"R2 reconstruction score: {R2}")
    return E, R2

base_lr = 5e-4
base_bs = 1024

bs = 1024
lr = base_lr * bs / base_bs

# hyperparameters
hyperparams_0 = {
    "learning_rate": lr,
    "batch_size": bs,
    "num_epochs": 1,
    "N_tokens": 3_000_000,
    "chat_format": "description",
    "alpha_tr": 1e-9,
    "alpha_cont": 1e-9,
    "alpha_IsoE": 1e-9,
    "alpha_dcy": 1.0,
    "alpha_cy": 0,
    "archi": "batchtopk",
    "d_model": d_model,
    "expansion_factor": 4,
    "L0": d_model//20,
    "seed": 45,
    "shared_init": False,
    "shared_weights": False,
}

hyperparam_1 = hyperparams_0.copy()
hyperparam_1.update({
    "shared_weights": True,
})

hyperparam_2 = hyperparams_0.copy()
hyperparam_2.update({
    "alpha_IsoE": 1e-3,
    "shared_weights": True,
})

hyperparam_3 = hyperparams_0.copy()
hyperparam_3.update({
    "alpha_IsoE": 1e-2,
    "shared_weights": True,
})

hyperparam_4 = hyperparams_0.copy()
hyperparam_4.update({
    "alpha_IsoE": 1e-1,
    "shared_weights": True,
})

hyperparam_5 = hyperparams_0.copy()
hyperparam_5.update({
    "alpha_IsoE": 1e-0,
    "shared_weights": True,
})

hyperparam_6 = hyperparams_0.copy()
hyperparam_6.update({
    "alpha_IsoE": 1e-3,
    "shared_weights": False,
})

hyperparam_7 = hyperparams_0.copy()
hyperparam_7.update({
    "alpha_IsoE": 1e-2,
    "shared_weights": False,
})

hyperparam_8 = hyperparams_0.copy()
hyperparam_8.update({
    "alpha_IsoE": 1e-1,
    "shared_weights": False,
})

hyperparam_9 = hyperparams_0.copy()
hyperparam_9.update({
    "alpha_IsoE": 1e-0,
    "shared_weights": False,
})

hyperparams_list = [hyperparams_0, hyperparam_1, hyperparam_2, hyperparam_3, hyperparam_4, hyperparam_5, hyperparam_6, hyperparam_7, hyperparam_8, hyperparam_9]
run_names = ["vanilla", "shared_weights",
             "IsoE_1e-3_shared", "IsoE_1e-2_shared", "IsoE_3e-2_shared", "IsoE_1e-0_shared",
             "IsoE_1e-3", "IsoE_1e-2", "IsoE_1e-1", "IsoE_1e-0",
            ]

all_layers = ["input"] + list(range(model.language_model.config.num_hidden_layers))
sub_layers = all_layers[::2]

if args.layer is not None:
    layer_arg = int(args.layer) if args.layer != "input" else "input"
    if layer_arg not in sub_layers:
        raise ValueError(f"Invalid layer {layer_arg}. Must be one of {sub_layers}")
    sub_layers = [layer_arg]
print(f"Subsampled layers: {sub_layers}")

# define all buffers

# hp_indices = (
#     [args.hp_idx] if args.hp_idx is not None
#     else range(0, len(hyperparams_list))
# )
hp_indices = [4]


already_done_dont_rerun = [
    # ("vanilla", "input"), ("vanilla", 9), ("vanilla", 19), ("vanilla", 29),
    # ("shared_weights", "input"), ("shared_weights", 9), ("shared_weights", 19), ("shared_weights", 29),
    # ("IsoE_1e-3_shared", "input"),
]

r2s = {}
data = {}

def _get_loader(chat_format, layer):
    buffer = TokenBuffer(
        layer=layer,
        chat_format=chat_format,
        select_img_only=(chat_format=="image"),
        select_txt_only=(chat_format=="description"),
        max_size=100_000, loader_batch_size=16,
        batch_size=hyperparams_0["batch_size"],
        seed=hyperparams_0["seed"],
    )
    ds = TokenBufferDataset(buffer)
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=None, # buffer already yields batches
        num_workers=0, # must be 0
        pin_memory=True,
    )
    return loader

chat_format = hyperparams_0["chat_format"]
other_format = "description" if chat_format == "image" else "image"

for idx in hp_indices:
    hyperparams = hyperparams_list[idx]
    print(f"Training SAE with hyperparameters set {idx}: {hyperparams}")

    train_loaders = []
    for layer in sub_layers:
        loader = _get_loader(chat_format, layer)
        other_loader = _get_loader(other_format, layer)
        train_loaders.append((loader, other_loader))

    loss = SAE_loss(
        alpha_tr=hyperparams["alpha_tr"],
        alpha_cont=hyperparams["alpha_cont"],
        alpha_IsoE=hyperparams["alpha_IsoE"],
        alpha_cy=hyperparams["alpha_cy"],
        alpha_dcy=hyperparams["alpha_dcy"],
    )

    for i, loader_pair in enumerate(train_loaders):
        if (run_names[idx], sub_layers[i]) in already_done_dont_rerun:
            print(f"Skipping already done run: {run_names[idx]} at layer {sub_layers[i]}")
            continue
        
        layer = sub_layers[i]
        run = wandb.init(
            project="multimodal_convergence",
            name=f"layer_{layer}",
            entity="serrelab",
            group=run_names[idx],
        )
        
        if run is not None:
            wandb.config.update(hyperparams)
        
        def _this_is_to_make_a_context_deleted_upon_exit():
            saes, _, _ = _train_cycle_isoE(loss=loss, train_loaders=loader_pair,
                model_name=model_name, d_model=d_model,
                archi=hyperparams["archi"],
                expansion_factor=hyperparams["expansion_factor"],
                top_k=hyperparams["L0"],
                lr=hyperparams["learning_rate"],
                epochs=hyperparams["num_epochs"],
                N_tokens=hyperparams["N_tokens"],
                batch_size=hyperparams["batch_size"],
                dataset_name="sharegpt4v_convergence",
                device=device, run=run,
                shared_init=hyperparams["shared_init"],
                shared_weights=hyperparams["shared_weights"],
            )
            
            sae_txt = saes[0].eval()
            sae_img = saes[1].eval()
            txt_loader = _get_loader(chat_format, layer)
            img_loader = _get_loader(other_format, layer)
            E_txt, R2_txt = get_SAE_energy(sae_txt, txt_loader)
            E_img, R2_img = get_SAE_energy(sae_img, img_loader)
            print(f"Final R2 scores: Text SAE: {R2_txt}, Image SAE: {R2_img}")
            print("\n")
            
            data[(run_names[idx], layer)] = (E_txt.cpu(), E_img.cpu())
            r2s[(run_names[idx], layer)] = (R2_txt, R2_img)
        
        _this_is_to_make_a_context_deleted_upon_exit()
        free()

        run.finish()

print("All runs finished. Saving results...")
print(f"R2 scores: {r2s}")
print(f"Energy norms: {data}")
with open(f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl", "wb") as f:
    pickle.dump({"r2s": r2s, "data": data}, f)