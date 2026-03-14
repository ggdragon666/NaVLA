import torch
from safetensors.torch import load_file
adapter_ckpt = load_file("adapter_model.safetensors")
torch.save(adapter_ckpt, "adapter_model.bin")

all_ckpt = torch.load("pytorch_model.bin")
all_ckpt = dict(all_ckpt)

non_lora_ckpt = {k: v for k, v in all_ckpt.items() if "lora_" not in k}
torch.save(non_lora_ckpt, "non_lora_trainables.bin")