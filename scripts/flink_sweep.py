"""One-factor LoRA comparisons against the published pending-draft pilot."""

import argparse
import gc
import json
import math
from pathlib import Path

import torch

from minillm import AutoModel, Trainer
from minillm.data.incremental import file_digest
from minillm.evaluation.suite import assess_batch, compare, load_suite
from scripts.compare_flink_sft import ROOT, SUITES, read
from scripts.experiment_flink import answer_loss

PILOT = Path("reports/flink-420-pilot-v1.json")
APPLIED = Path("reports/flink-applied-v1.json")
VARIANTS = ("second_pass", "higher_lr", "rank16")
TOPICS = (*SUITES, "flink_applied_v1")


def settings(pilot, variant):
    opts = pilot["training"].copy()
    if variant == "higher_lr":
        opts["lr"] = 3e-4
    elif variant == "rank16":
        opts.update(rank=16, alpha=32)
    elif variant != "second_pass":
        raise ValueError(variant)
    return opts


def expand(weights):
    """Keep B @ A unchanged while adding eight trainable directions."""
    result = {}
    for name, tensor in weights.items():
        if ".lora_A." in name and tensor.size(0) == 8:
            extra = torch.nn.init.kaiming_uniform_(torch.empty_like(tensor), a=math.sqrt(5))
            result[name] = torch.cat((tensor, extra))
        elif ".lora_B." in name and tensor.size(1) == 8:
            result[name] = torch.cat((tensor, torch.zeros_like(tensor)), dim=1)
        else:
            raise ValueError(f"Unexpected rank-8 adapter weight: {name}")
    return result


def wider_model(parent):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    model = AutoModel.from_pretrained(parent, device="cpu")
    weights = expand(get_peft_model_state_dict(model.net))
    model.net = model.net.unload()
    # PEFT unload removes the layers but can leave the old adapter metadata.
    if hasattr(model.net, "peft_config"):
        del model.net.peft_config
    model.enable_lora(16, 32)
    set_peft_model_state_dict(model.net, weights)
    loaded = get_peft_model_state_dict(model.net)
    if loaded.keys() != weights.keys() or any(not torch.equal(loaded[k], v) for k, v in weights.items()):
        raise ValueError("Rank expansion failed")
    return model


def verify(path, digest):
    if file_digest(path) != digest:
        raise ValueError(f"Input changed: {path}")


def run(variant, folder, output, threads):
    pilot = json.loads(PILOT.read_text())
    applied = json.loads(APPLIED.read_text())
    data = folder / "pending-experiment.jsonl"
    verify(data, pilot["train_sha256"])
    for path, digest in pilot["inputs"].items():
        verify(Path(path), digest)
    verify(Path(f"configs/evaluation/{TOPICS[-1]}.yaml"), applied["suite_sha256"])
    if not applied["batch_suite"] or applied["max_new_tokens"] != pilot["max_new_tokens"]:
        raise ValueError("Inconsistent decoding settings")
    parent = Path(pilot["parent"])
    if variant == "second_pass":
        parent = folder / "experimental-adapter"
        verify(parent / "adapter_model.safetensors", pilot["adapter_sha256"])
    opts = settings(pilot, variant)
    target = output / variant
    target.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(threads)
    torch.manual_seed(pilot["seed"])
    model = wider_model(parent) if variant == "rank16" else AutoModel.from_pretrained(parent, device="cpu")
    trainer = Trainer(model)
    print(variant, "training", opts, flush=True)
    loss = trainer.sft(data, **opts)
    trainer.save(target / "adapter")
    del trainer, model
    gc.collect()
    result = dict(variant=variant, experimental=True, training=opts, seed=pilot["seed"], threads=threads,
                  parent=str(parent), train_sha256=file_digest(data), train_loss=loss,
                  pilot_sha256=file_digest(PILOT), applied_sha256=file_digest(APPLIED),
                  max_new_tokens=pilot["max_new_tokens"],
                  adapter_sha256=file_digest(target / "adapter/adapter_model.safetensors"))
    model = AutoModel.from_pretrained(target / "adapter", device="cpu")
    model.eval()
    result["answer_loss"] = {s: answer_loss(model, read(ROOT / f"{s}.jsonl")) for s in ("validation", "test")}
    print(variant, result["answer_loss"], flush=True)
    for name in TOPICS:
        suite = load_suite(Path(f"configs/evaluation/{name}.yaml"))
        baseline = applied["candidate"] if name == TOPICS[-1] else pilot["after"][name]
        scores = assess_batch(model, suite["cases"], pilot["max_new_tokens"])
        scores["gate"] = compare(scores, baseline, suite["thresholds"])
        result[name] = scores
        print(variant, name, scores["scores"], flush=True)
    (target / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


def summarize(folder, output, threads):
    """Measure all final adapters on the same 40 previously seen examples."""
    pilot = json.loads(PILOT.read_text())
    data = folder / "pending-experiment.jsonl"
    verify(data, pilot["train_sha256"])
    probe = [r for r in read(data) if r.get("status") == "pending"][:40]
    if len(probe) != 40:
        raise ValueError("Missing training examples")
    adapters = {"control": (folder / "experimental-adapter", pilot["adapter_sha256"])}
    results = {}
    for name in VARIANTS:
        path = output / name
        result = json.loads((path / "report.json").read_text())
        verify(PILOT, result["pilot_sha256"])
        verify(APPLIED, result["applied_sha256"])
        if result["variant"] != name or not all(suite in result for suite in TOPICS):
            raise ValueError(f"Incomplete run: {name}")
        results[name] = result
        adapters[name] = (path / "adapter", result["adapter_sha256"])
    torch.set_num_threads(threads)
    probe_loss = {}
    for name, (path, digest) in adapters.items():
        verify(path / "adapter_model.safetensors", digest)
        model = AutoModel.from_pretrained(path, device="cpu")
        model.eval()
        probe_loss[name] = answer_loss(model, probe)
        print(name, probe_loss[name], flush=True)
        del model
        gc.collect()
    report = dict(probe_size=len(probe), probe_loss=probe_loss, results=results)
    with (output / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=(*VARIANTS, "summarize"))
    parser.add_argument("--pilot", type=Path, default=Path("outputs/flink-420-pilot-v1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.variant == "summarize":
        summarize(args.pilot, args.output, args.threads)
    else:
        run(args.variant, args.pilot, args.output, args.threads)
