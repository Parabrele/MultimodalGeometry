# pipeline to extract activations and save them to disk
# to be launched with :
# torchrun --nproc_per_node=NUM_GPUS activation_extraction.py

import os
import argparse
try:
    from src.paths import SHAREGPT4V_DIR
except ImportError:  # run as `python src/activation_extraction.py`
    from paths import SHAREGPT4V_DIR

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from transformers import LlavaForConditionalGeneration, AutoProcessor
from nnsight import NNsight

from datasets import load_dataset

from PIL import Image


# -------------------------
# Arguments
# -------------------------


def parse_args():
    parser = argparse.ArgumentParser()

    # data
    parser.add_argument("--data_path", type=str, default=f"{SHAREGPT4V_DIR}/")
    parser.add_argument("--return_type", type=str, default="description", choices=["image", "description", "image-description", "description-image"], help="What to return from the dataset. A-B means the sequence contains A followed by B and we extract activations of B contextualized by A.")

    # model
    parser.add_argument("--model_name", type=str, default="llava-hf/llava-1.5-7b-hf")

    # dataloader
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)

    # extraction
    parser.add_argument(
        "--layers",
        type=str,
        default="input,0-19",
        help="Layer spec, e.g. 'input,0-19,23' to extract input and layers 0 to 19 and layer 23. Format: 'all', 'i', 'i-j', 'i-j:k' (every k layers from i to j), separated by commas. i can be an integer or the string input."
    )
    parser.add_argument("--max_steps", type=int, default=None)
    
    # seeding
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()

# parse the layer spec into a list of layer indices
def parse_layer_spec(layer_spec_str, num_layers):
    layer_indices = set()
    specs = layer_spec_str.split(',')
    for spec in specs:
        if spec == 'all':
            # add all numbered layers
            layer_indices.update(range(num_layers))
            # also add input layer
            layer_indices.add('input')
        elif spec == 'input':
            layer_indices.add('input')
        elif '-' in spec:
            if ':' not in spec:
                spec = spec + ':1'
            range_part, step_part = spec.split(':')
            start_str, end_str = range_part.split('-')
            step, start, end = int(step_part), int(start_str), int(end_str)
            layer_indices.update(range(start, end + 1, step))
        elif spec.isdigit(): # single integer
            layer_indices.add(int(spec))
        else:
            raise ValueError(f"Invalid layer spec: {spec}. Must be 'all', 'input', 'i', 'i-j', or 'i-j:k'.")
    return sorted(layer_indices)

# -------------------------
# The dataset
# -------------------------

class ShareGPT4VDataset(torch.utils.data.Dataset):
    def __init__(self, path=f'{SHAREGPT4V_DIR}/', return_type="description"):
        if return_type not in ["image", "description", "image-description", "description-image", "VQA"]:
            raise ValueError("return_type must be one of ['image', 'description', 'image-description', 'description-image', 'VQA']")
        self.return_type = return_type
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
        
        if self.return_type in ["image", "image-description", "description-image", "VQA"]:
            # load the image from path
            image_path = os.path.join(self.path, item['image'])
            try:
                image = Image.open(image_path).convert("RGB")
            except Exception as e:
                return None
        
        if self.return_type in ["description", "image-description", "description-image", "VQA"]:
            question = item['conversations'][0]['value']
            img_before = True if "<image>\n" in question else False
            question = question.replace("\n<image>", "").replace("<image>\n", "")
            description = item['conversations'][1]['value']
        
        if self.return_type == "image":
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                    ],
                },
            ]
        elif self.return_type == "description":
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"{description}"},
                    ],
                },
            ]
        elif self.return_type == "image-description":
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": f"{description}"},
                    ],
                },
            ]
        elif self.return_type == "description-image":
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"{description}"},
                        {"type": "image", "image": image},
                    ],
                },
            ]
        elif self.return_type == "VQA":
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
            raise ValueError(f"Invalid return_type. Must be one of ['image', 'description', 'image-description', 'description-image', 'VQA'], got {self.return_type}")
            
        return conversation

def get_collate_with_processor(processor):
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
    return collate_fn

# -------------------------
# distributed setup
# -------------------------

def setup_distributed():
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


# -------------------------
# main
# -------------------------

def main():
    local_rank = setup_distributed()
    device = torch.device(f"cuda:{local_rank}")

    torch.set_grad_enabled(False) # disable all gradients by default
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
    # -------------------------
    # model + processor
    # -------------------------
    model = LlavaForConditionalGeneration.from_pretrained(
        "llava-hf/llava-1.5-7b-hf",
        torch_dtype=torch.float16,
    ).to(device)

    model.eval()
    model = NNsight(model)

    # wrap AFTER moving to device
    model = DDP(model, device_ids=[local_rank])

    processor = AutoProcessor.from_pretrained(
        "llava-hf/llava-1.5-7b-hf"
    )

    # -------------------------
    # dataset + dataloader
    # -------------------------
    dataset = ShareGPT4VDataset(return_type="image-description")

    sampler = DistributedSampler(
        dataset,
        shuffle=True,
        drop_last=True,
    )
    
    loader = DataLoader(
        dataset,
        batch_size=4,                 # per-GPU batch size
        sampler=sampler,
        collate_fn=get_collate_with_processor(processor),
        num_workers=4,
        pin_memory=True,
    )

    # -------------------------
    # forward-only loop
    # -------------------------
    for step, inputs in enumerate(loader):
        # move batch to local GPU
        inputs = {
            k: v.to(device, non_blocking=True)
            for k, v in inputs.items()
        }

        # forward pass only
        with model.module.trace(inputs) as tracer:
            _ = model.module(**inputs)

            # example: grab layer 20 hidden states
            acts = model.module.model.layers[20].output[0]
            # acts shape: (batch, seq, d_model)

        # here is where you would:
        # - reshape
        # - move to CPU
        # - write to disk

        if step % 10 == 0 and local_rank == 0:
            print(f"step {step} done")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()