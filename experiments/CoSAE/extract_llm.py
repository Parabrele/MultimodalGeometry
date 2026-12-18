import os, gc, sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root, on any machine
os.chdir(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)
from src.paths import GREGOIRE_DIR

import torch
from src.saebench_dataset_utils import get_multi_label_train_test_data

from nnsight import LanguageModel

from src.utils import ExtractionConfig, extract_activations_for_dataset, save_hidden_dicts

from tqdm import tqdm

def free():
    gc.collect()
    torch.cuda.empty_cache()

os.environ["TOKENIZERS_PARALLELISM"] = "false"

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_grad_enabled(False)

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

all_ds_names = [
    "LabHC/bias_in_bios",
    "canrager/amazon_reviews_mcauley_1and5",
    # "canrager/amazon_reviews_mcauley_1and5_sentiment",
    # "codeparrot/github-code", # dataset broken - Dataset scripts are no longer supported, but found github-code.py
    "fancyzhx/ag_news",
    "Helsinki-NLP/europarl",
]

for ds_name in all_ds_names:
    out_dir = os.path.join(f"{GREGOIRE_DIR}/llm_activations", ds_name)
    os.makedirs(out_dir, exist_ok=True)

    ds_train, ds_test = get_multi_label_train_test_data(ds_name, 10**3, 10**3, 42)
    cfg = ExtractionConfig(
        ctx_len=512,
        io="out",
        skip_first_n_tokens=50 if ds_name == "codeparrot/github-code" else 0, # skip license headers for github-code
        device=device,
        tracer_kwargs={"scan": False, "validate": False},
        add_special_tokens=True,
    )
    
    for split in range(2):
        ds = ds_train if split else ds_test
        hidden_dict_gemma, hidden_dict_llama = extract_activations_for_dataset(
            ds, gemma, gemma_layer, llama, llama_layer, cfg
        )

        out_dir_ = os.path.join(out_dir, ("train" if split else "test"))
        save_hidden_dicts(gemma_name, llama_name, hidden_dict_gemma, hidden_dict_llama, out_dir_)
