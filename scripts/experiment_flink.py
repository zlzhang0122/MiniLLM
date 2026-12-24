"""Small CPU pilot comparing matched updates with and without SFT replay."""

import argparse
import gc
import json
import random
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy
from torch.nn.utils.rnn import pad_sequence

from minillm import AutoModel, Trainer
from minillm.data.collator import batches
from minillm.data.incremental import file_digest
from minillm.data.snapshots import verify
from minillm.evaluation.suite import load_suite, score_answers


def plan(root, seed):
    def read(name):
        return [json.loads(line) for line in (root / name).read_text().splitlines() if line.strip()]

    rng = random.Random(seed)
    rows = read("sft/train.jsonl")
    if len(rows) != 25 or len({r["prompt"] for r in rows}) != 25:
        raise ValueError("实验需要原始 25 条互异的 Flink 训练问答")
    old, new = rows[:15], rows[15:]
    replay = rng.sample(old, 5)
    mixed = [row for i, past in enumerate(replay) for row in (*new[2*i:2*i+2], past)]
    cpt = rng.sample(read("cpt/train.jsonl"), 16)
    return dict(cpt=cpt, sft=old, new=new, replay=mixed), read("sft/test.jsonl")


@torch.inference_mode()
def answer_loss(model, rows):
    examples = (model.example((r["prompt"], r["response"]), True) for r in rows)
    total = count = 0
    for x, y in batches(examples, 4, model.device):
        total += cross_entropy(model(x).transpose(1, 2), y, reduction="sum").item()
        count += (y != -100).sum().item()
    return total / count


@torch.inference_mode()
def evaluate(model, groups, cases, limit):
    model.eval()
    losses = {name: answer_loss(model, rows) for name, rows in groups.items()}
    # Left padding keeps the last input token aligned for batched greedy decoding.
    prompts = [torch.tensor(model.prompt(c["prompt"])) for c in cases]
    pad = model.tokenizer.pad_token_id
    ids = pad_sequence(prompts, batch_first=True, padding_value=pad, padding_side="left")
    output = model.net.generate(input_ids=ids, attention_mask=ids.ne(pad).long(), do_sample=False,
                                max_new_tokens=limit, pad_token_id=pad)
    answers = model.tokenizer.batch_decode(output[:, ids.size(1):], skip_special_tokens=True)
    return dict(answer_loss=losses, **score_answers(cases, (a.strip() for a in answers)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seed = 42
    torch.manual_seed(seed)
    torch.set_num_threads(6)
    version = verify(args.dataset)["version"]
    data, test = plan(args.dataset, seed)
    suite = Path("configs/evaluation/flink_holdout_v1.yaml")
    cases = load_suite(suite)["cases"]
    groups = dict(old=data["sft"], new=data["new"], test=test)
    opts = dict(use_lora=True, rank=8, alpha=16, lr=1e-4, epochs=1)
    results = {}
    report = dict(model=args.model, dataset=version, seed=seed, training=opts, max_new_tokens=32,
                  suite_sha256=file_digest(suite), results=results)
    args.output.mkdir(parents=True, exist_ok=False)
    model = AutoModel.from_pretrained(args.model, device="cpu")
    for stage in ("base", "cpt", "sft", "new", "replay"):
        print(stage, flush=True)
        result = {}
        if stage != "base":
            if stage == "replay":
                del model
                gc.collect()
                model = AutoModel.from_pretrained(args.output / "sft", device="cpu")
            path = args.output / f"{stage}.jsonl"
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data[stage]))
            batch = 3 if stage in ("sft", "replay") else 2
            trainer = Trainer(model)
            fit = trainer.pretrain if stage == "cpt" else trainer.sft
            loss = fit(path, batch_size=batch, **opts)
            trainer.save(args.output / stage)
            del fit, trainer
            result.update(train_loss=loss, batch_size=batch, rows=len(data[stage]), sha256=file_digest(path))
        result.update(evaluate(model, groups, cases, report["max_new_tokens"]))
        results[stage] = result
        print(result["answer_loss"], result["scores"], flush=True)
        (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
