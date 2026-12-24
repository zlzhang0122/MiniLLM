"""Single-device Wan 2.1 LoRA training from cached video and text tensors."""
import argparse
from pathlib import Path

import torch
from diffusers import WanTransformer3DModel
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader

from .data import CachedPairs


def add_lora(model, rank):
    config = LoraConfig(r=rank, lora_alpha=rank, bias="none",
                        target_modules=["to_q", "to_k", "to_v", "to_out.0"])
    return get_peft_model(model, config)


def train(model, pairs, steps, lr, batch_size=1):
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr)
    loader = DataLoader(pairs, batch_size=batch_size, shuffle=True)
    model.train()
    step = 0
    while step < steps:
        for clean, text in loader:
            clean = clean.to(model.device, torch.float32)
            text = text.to(model.device, model.dtype)
            # Wan uses increasing noise, the reverse of the MiniVideo demo.
            t = torch.randint(1, 1001, (len(clean),), device=model.device)
            sigma = t.float().view(-1, 1, 1, 1, 1) / 1000
            noise = torch.randn_like(clean)
            noisy = torch.lerp(clean, noise, sigma)
            prediction = model(hidden_states=noisy.to(model.dtype), timestep=t.float(),
                               encoder_hidden_states=text).sample
            loss = torch.nn.functional.mse_loss(prediction.float(), noise - clean)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            if step == 1 or step % 10 == 0 or step == steps:
                print(f"step={step} loss={loss.item():.6f}")
            if step == steps:
                return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.steps, args.rank, args.batch_size, args.lr) <= 0 or args.output.exists():
        parser.error("use positive training parameters and a new adapter directory")
    torch.manual_seed(args.seed)
    path = args.model.resolve(strict=True)
    pairs = CachedPairs(args.cache, path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    model = WanTransformer3DModel.from_pretrained(
        str(path / "transformer"), local_files_only=True, torch_dtype=dtype
    ).to(device)
    adapter = add_lora(model, args.rank)
    adapter.print_trainable_parameters()
    train(adapter, pairs, args.steps, args.lr, args.batch_size)
    adapter.save_pretrained(args.output)


if __name__ == "__main__":
    main()
