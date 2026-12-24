"""Distributed Wan 2.1 LoRA training from cached video and text tensors."""
import argparse
import json
import math
from contextlib import ExitStack, nullcontext
from pathlib import Path
from time import monotonic

from accelerate import PartialState, DistributedType
from torch.nn.parallel import DistributedDataParallel

import torch
from diffusers import WanTransformer3DModel
from peft import LoraConfig, get_peft_model

from .data import CachedPairs
from .wan_training import Batches, flow_loss, learning_rate, step_rng


def add_lora(model, rank):
    config = LoraConfig(r=rank, lora_alpha=rank, bias="none",
                        target_modules=["to_q", "to_k", "to_v", "to_out.0"])
    return get_peft_model(model, config)


def save_state(output, model, optimizer, step, config):
    weights = {k: p.detach().cpu() for k, p in model.named_parameters() if p.requires_grad}
    tmp = output / "latest.tmp"
    torch.save(dict(weights=weights, optimizer=optimizer.state_dict(), step=step, config=config), tmp)
    tmp.replace(output / "latest.pt")


def restore(path, model, optimizer, config):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["config"] != config:
        raise ValueError("resume requires the same training configuration, cache and world size")
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if params.keys() != state["weights"].keys():
        raise ValueError("adapter parameters changed")
    with torch.no_grad():
        for name, param in params.items():
            param.copy_(state["weights"][name])
    optimizer.load_state_dict(state["optimizer"])
    return state["step"]


def trim_metrics(output, step):
    # A crash can leave metrics after the last durable optimizer update.
    path = output / "metrics.jsonl"
    if not path.exists():
        return
    tmp = output / "metrics.tmp"
    with path.open() as source, tmp.open("w") as target:
        for line in source:
            if not line.endswith("\n") or json.loads(line)["step"] > step:
                break
            target.write(line)
    tmp.replace(path)


def validate(adapter, config, output, step):
    from diffusers import WanPipeline
    from .wan import write_mp4

    # Reuse the live transformer with active LoRA layers, without merging.
    adapter.eval()
    try:
        pipe = WanPipeline.from_pretrained(config["model"], transformer=None,
                                           local_files_only=True, torch_dtype=adapter.dtype)
        pipe.vae.to(dtype=torch.float32)
        pipe.to(adapter.device)
        pipe.register_modules(transformer=adapter.get_base_model())
        frames = pipe(prompt=config["validation_prompt"], height=config["height"],
                      width=config["width"], num_frames=config["frames"],
                      num_inference_steps=config["validation_steps"],
                      generator=torch.Generator().manual_seed(config["seed"]),
                      output_type="np").frames[0]
        write_mp4(output / f"sample-{step:08d}.mp4", frames, config["fps"])
    finally:
        adapter.train()


def train(model, pairs, steps, lr, batch_size=1, *, accumulation=1, warmup=0,
          schedule="constant", sampling="uniform", dropout=0., weighted=False,
          beta=0., seed=42, output=None, resume=False, save_every=100,
          validation_every=0, tensorboard=False, metadata=None):
    state = PartialState()
    world, rank = state.num_processes, state.process_index
    if state.distributed_type not in (DistributedType.NO, DistributedType.MULTI_GPU,
                                      DistributedType.MULTI_CPU):
        raise ValueError("use single device or Accelerate DDP")
    batches = Batches(pairs, dropout, weighted, beta > 0)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr)
    config = dict(metadata or {}, world=world, lr=lr, batch_size=batch_size,
                  accumulation=accumulation, warmup=warmup, schedule=schedule,
                  sampling=sampling, dropout=dropout, weighted=weighted, beta=beta,
                  seed=seed, dtype=str(model.dtype), cosine_steps=steps if schedule == "cosine" else None)
    start = restore(output / "latest.pt", model, optimizer, config) if resume else 0
    if start >= steps:
        raise ValueError("--steps must exceed completed steps")
    if output and state.is_main_process:
        if not resume:
            output.mkdir(parents=True, exist_ok=False)
        else:
            trim_metrics(output, start)
        (output / "config.json").write_text(json.dumps(dict(config, steps=steps), indent=2))
    state.wait_for_everyone()
    network = DistributedDataParallel(model, broadcast_buffers=False) if world > 1 else model
    model.train()
    with ExitStack() as stack:
        writer = log = None
        if output and state.is_main_process:
            if tensorboard:
                from torch.utils.tensorboard import SummaryWriter
                writer = stack.enter_context(SummaryWriter(str(output / "events"), purge_step=start+1))
            log = stack.enter_context((output / "metrics.jsonl").open("a", buffering=1))
        for step in range(start + 1, steps + 1):
            begin = monotonic()
            rng = step_rng(seed, step, rank, world)
            rate = learning_rate(lr, step, warmup, schedule, steps)
            optimizer.param_groups[0]["lr"] = rate
            optimizer.zero_grad(set_to_none=True)
            total = torch.zeros((), device=model.device)
            for i in range(accumulation):
                sync = world == 1 or i == accumulation - 1
                with nullcontext() if sync else network.no_sync():
                    batch = batches.sample(batch_size, rng)
                    loss = flow_loss(network, model, batch, sampling, beta) / accumulation
                    loss.backward()
                    total += loss.detach()
            norm = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            optimizer.step()
            if world > 1:
                torch.distributed.all_reduce(total)
            preview = validation_every and (step % validation_every == 0 or step == steps)
            if state.is_main_process:
                metrics = dict(loss=total.item()/world, lr=rate, grad_norm=norm.item(),
                               seconds=monotonic()-begin)
                if model.device.type == "cuda":
                    metrics["peak_allocated_mb"] = torch.cuda.max_memory_allocated() / 2**20
                if log:
                    print(json.dumps(dict(metrics, step=step)), file=log)
                if writer:
                    for key, value in metrics.items():
                        writer.add_scalar("train/" + key, value, step)
                if step == start+1 or step % 10 == 0 or step == steps:
                    print(f"step={step} loss={metrics['loss']:.6f} lr={rate:.3g}", flush=True)
                if output and (step % save_every == 0 or step == steps or preview):
                    save_state(output, model, optimizer, step, config)
                    model.save_pretrained(output)
                if preview:
                    validate(model, config, output, step)
            if preview:
                state.wait_for_everyone()
        state.wait_for_everyone()


def main():
    parser = argparse.ArgumentParser()
    for name in ("model", "cache", "output"):
        parser.add_argument(name, type=Path)
    for name, default in {"steps": 100, "rank": 8, "batch-size": 1, "seed": 42,
                          "accumulation": 1, "warmup": 0, "save-every": 100,
                          "validation-every": 0, "validation-steps": 30,
                          "height": 256, "width": 256}.items():
        parser.add_argument("--" + name, type=int, default=default)
    for name in ("resume", "tensorboard", "gradient-checkpointing", "quality-weighted"):
        parser.add_argument("--" + name, action="store_true")
    parser.add_argument("--validation-prompt")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--caption-dropout", type=float, default=0.)
    parser.add_argument("--preference-beta", type=float, default=0.)
    parser.add_argument("--schedule", choices=["constant", "cosine"], default="constant")
    parser.add_argument("--sampling", choices=["uniform", "logit-normal"], default="uniform")
    args = parser.parse_args()
    if (min(args.steps, args.rank, args.batch_size, args.accumulation, args.save_every,
            args.validation_steps, args.height, args.width) <= 0 or
            not 0 <= args.warmup < args.steps or not 0 <= args.caption_dropout <= 1 or
            not 0 < args.lr < math.inf or not 0 <= args.preference_beta < math.inf):
        parser.error("invalid training parameters")
    if (args.validation_every < 0 or bool(args.validation_every) != bool(args.validation_prompt)
            or args.height % 16 or args.width % 16):
        parser.error("supply validation interval and prompt together, sizes in multiples of 16")
    state = PartialState()
    torch.manual_seed(args.seed)
    path = args.model.resolve(strict=True)
    pairs = CachedPairs(args.cache, path)
    device = state.device
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model = WanTransformer3DModel.from_pretrained(
        str(path / "transformer"), local_files_only=True,
        torch_dtype=torch.bfloat16 if bf16 else torch.float32
    ).to(device)
    if args.gradient_checkpointing:
        model.enable_gradient_checkpointing()
    adapter = add_lora(model, args.rank)
    if state.is_main_process:
        adapter.print_trainable_parameters()
    metadata = dict(model=str(path), cache=str(args.cache.resolve()), cache_id=pairs.info.get("id"),
                    rank=args.rank, gradient_checkpointing=args.gradient_checkpointing,
                    validation_prompt=args.validation_prompt, validation_steps=args.validation_steps,
                    height=args.height, width=args.width, frames=pairs.info.get("frames", 17),
                    fps=pairs.info.get("fps", 8))
    train(adapter, pairs, args.steps, args.lr, args.batch_size, accumulation=args.accumulation,
          warmup=args.warmup, schedule=args.schedule, sampling=args.sampling,
          dropout=args.caption_dropout, weighted=args.quality_weighted, beta=args.preference_beta,
          seed=args.seed, output=args.output, resume=args.resume, save_every=args.save_every,
          validation_every=args.validation_every, tensorboard=args.tensorboard, metadata=metadata)


if __name__ == "__main__":
    main()
