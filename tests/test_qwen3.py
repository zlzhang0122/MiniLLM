import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import torch
import yaml

from minillm import AutoModel, LLM, Trainer
from minillm.data.builder import build
from minillm.evaluation.qwen3 import evaluate

DATA = Path(__file__).resolve().parents[1] / "data/bigdata"


class DataTests(unittest.TestCase):
    def test_rebuild_and_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(DATA / "raw", root / "raw")
            shutil.copy(DATA / "questions.tsv", root)
            report = build(root)
            self.assertEqual(report, json.loads((DATA / "manifest.json").read_text()))
            seen = set()
            for split in ("train", "validation", "test"):
                sources = set()
                for kind in ("sft", "cpt"):
                    name = f"{kind}/{split}.jsonl"
                    self.assertEqual((root / name).read_bytes(), (DATA / name).read_bytes())
                    sources.update(json.loads(row)["source"] for row in
                                   (root / name).read_text().splitlines())
                if split == "train":
                    for row in (DATA / "dpo/train.jsonl").read_text().splitlines():
                        self.assertIn(json.loads(row)["source"], sources)
                self.assertTrue(sources.isdisjoint(seen))
                seen.update(sources)


@unittest.skipUnless(importlib.util.find_spec("peft"), "需要 qwen3 可选依赖")
class QwenTests(unittest.TestCase):
    def setUp(self):
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)
        self.root = Path(tempdir.name)
        base = self.base = self.root / "base"
        raw = Tokenizer(models.WordLevel({"[UNK]": 0, "[EOS]": 1, "Q": 2,
                                           "A": 3, "B": 4}, unk_token="[UNK]"))
        raw.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="[EOS]",
                                           unk_token="[UNK]", pad_token="[EOS]")
        tokenizer.chat_template = "{{ messages[0]['content'] }} Q"
        tokenizer.save_pretrained(base)
        config = Qwen3Config(vocab_size=5, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=1, num_attention_heads=2, head_dim=8,
                             num_key_value_heads=1, sliding_window=None, eos_token_id=1, bos_token_id=2)
        Qwen3ForCausalLM(config).save_pretrained(base)

    def test_agent_workflow(self):
        from minillm import cli

        data = self.root / "dataset"
        (data / "sft").mkdir(parents=True)
        for split in ("train", "validation", "test"):
            name = f"sft/{split}.jsonl"
            (data / name).write_text((DATA / name).read_text().splitlines()[0])
        cfg = yaml.safe_load(Path("configs/training/qwen3.yaml").read_text())
        config = self.root / "config.yaml"
        cfg.update(threads=1, max_new_tokens=2)
        config.write_text(yaml.safe_dump(cfg))
        recipe = self.root / "workflow.yaml"
        values = dict(config=str(config), model=str(self.base), dataset=str(data), device="cpu")
        recipe.write_text(yaml.safe_dump(dict(training=dict(name="qwen3_submit", arguments=values),
                                              suite="configs/evaluation/flink.yaml", max_tokens=1)))
        args = cli.build()[0].parse_args(["workflow", "submit", "--job-id", "qwen", "--recipe", str(recipe),
                                         "--jobs-dir", str(self.root / "jobs"), "--wait",
                                         "--registry", str(self.root / "registry.sqlite")])
        state = args.handler(args)
        self.assertEqual(state["workflow"]["status"], "succeeded", state["workflow"])
        self.assertTrue(Path(state["workflow"]["report"]).is_file())

        (data / "sft/test.jsonl").unlink()
        recipe.write_text(yaml.safe_dump(dict(training=dict(name="qwen3_submit", arguments=values),
                                              suite="configs/evaluation/flink.yaml", max_tokens=1,
                                              grid=dict(rank=[2], lr=[0.0002], epochs=[1], batch_size=[1]))))
        args = cli.build()[0].parse_args(["goal", "submit", "--goal-id", "qsearch", "--recipe", str(recipe),
                                         "--jobs-dir", str(self.root / "jobs"), "--wait", "--target-score", "0",
                                         "--registry", str(self.root / "registry.sqlite")])
        result = args.handler(args)
        self.assertEqual(result["status"], "succeeded", result)
        metrics = json.loads((self.root / "jobs/qsearch.goal-001/model/metrics.json").read_text())
        self.assertNotIn("after_test", metrics)
        self.assertEqual(metrics["config"]["training"]["rank"], 2)

    def test_agent_job(self):
        self.check_agent_job(1)

    @unittest.skipUnless(torch.distributed.is_gloo_available(), "需要 Gloo")
    def test_distributed_agent_job(self):
        import socket
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
        except PermissionError:
            self.skipTest("Gloo 需要本地 socket 通信权限")
        self.check_agent_job(2)

    def check_agent_job(self, world_size):
        import io
        from unittest.mock import patch
        from minillm.cli import build

        parser, _ = build()

        def call(tool, **arguments):
            request = json.dumps(dict(name=tool, arguments=arguments))
            with patch("sys.stdin", io.StringIO(request)):
                args = parser.parse_args(["call"])
                return args.handler(args)

        cfg = yaml.safe_load(Path("configs/training/qwen3.yaml").read_text())
        config = self.root / "config.yaml"
        cfg.update(threads=1, max_new_tokens=2)
        config.write_text(yaml.safe_dump(cfg))
        root = self.root / "dataset"
        for stage in ("cpt", "sft", "dpo"):
            (root / stage).mkdir(parents=True)
            for split in (["train", "validation", "test"] if stage == "sft" else ["train"]):
                name = f"{stage}/{split}.jsonl"
                (root / name).write_text((DATA / name).read_text().splitlines()[0])
        job = dict(job_id="qwen", jobs_dir=str(self.root / "jobs"))
        args = dict(job, config=str(config), model=str(self.base), dataset=str(root),
                    stage="cpt-sft-dpo", pause_after=1, world_size=world_size)
        if world_size == 1:
            datasets = str(self.root / "datasets")
            version = call("dataset_register", name="qa", datasets_dir=datasets, dataset=str(root))
            args.update(dataset="@qa", datasets_dir=datasets)
        preview = call("qwen3_submit", **args, dry_run=True)
        self.assertEqual(preview["plan"]["total_steps"], 3)
        self.assertFalse(Path(job["jobs_dir"]).exists())
        with self.assertRaises(ValueError):
            call("qwen3_submit", **args, plan_hash="invalid")
        paused = call("qwen3_submit", **args, wait=True, plan_hash=preview["plan_hash"])
        self.assertEqual(paused["status"], "paused")
        self.assertEqual(paused["checkpoint"]["global_step"], 1)
        shutil.rmtree(root)
        if world_size == 1:
            tokenizer = self.base / "tokenizer_config.json"
            original = tokenizer.read_bytes()
            tokenizer.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "模型文件与计划不一致"):
                call("job_resume", **job, wait=True)
            self.assertEqual(call("job_status", **job)["status"], "failed")
            tokenizer.write_bytes(original)
        done = call("job_resume", **job, wait=True)
        self.assertEqual(done["status"], "succeeded")
        self.assertEqual(done["checkpoint"]["global_step"], 3)
        metrics = call("job_metrics", **job)
        self.assertEqual([r["stage"] for r in metrics["history"]], ["cpt", "sft", "dpo"])
        self.assertEqual(metrics["latest"]["total_steps"], 3)
        self.assertIsNotNone(metrics["latest"]["validation_loss"])
        db = str(self.root / "registry.sqlite")
        call("model_register", **job, registry=db, name="qwen-v1")
        out = Path(done["model"])
        report = json.loads((out / "metrics.json").read_text())
        self.assertTrue((out / "best/adapter_model.safetensors").is_file())
        result = call("qwen3_evaluate", model="@qwen-v1", registry=db, max_tokens=2,
                      dataset=str(out.parent / "inputs/sft/test.jsonl"))
        self.assertEqual(result, report["after_test"])
        if world_size == 1:
            from minillm.data.incremental import prepare
            self.assertEqual(report["snapshot"]["version"], version["version"])
            self.assertEqual(call("qwen3_evaluate", model="@qwen-v1", registry=db, max_tokens=2,
                                  dataset="@qa", datasets_dir=datasets), result)
            trace = call("dataset_lineage", name="qa", datasets_dir=datasets,
                         jobs_dir=job["jobs_dir"], registry=db)
            self.assertEqual(trace["models"], ["qwen-v1"])
            incoming = self.root / "incoming"
            (incoming / "sft").mkdir(parents=True)
            (incoming / "sft/train.jsonl").write_text('{"prompt":"new","response":"A"}')
            update = self.root / "update-run"
            update.mkdir()
            prepare(out, incoming, update, ["sft"], 0, 42)
            (out.parent / "inputs/sft/test.jsonl").write_text('{"prompt":"changed","response":"B"}')
            with self.assertRaisesRegex(ValueError, "任务输入已变化"):
                prepare(out, incoming, update, ["sft"], 0, 42)

    def test_agent_evaluation(self):
        from minillm.cli import build
        from minillm.evaluation.suite import load_suite

        args = build()[0].parse_args(["evaluation", "run", "--model", str(self.base),
                                     "--max-tokens", "2"])
        report = args.handler(args)
        cases = load_suite(Path(args.suite))["cases"]
        self.assertEqual([row["id"] for row in report["candidate"]["examples"]],
                         [case["id"] for case in cases])

    def test_update_pipeline(self):
        from unittest.mock import patch
        from minillm.registry import resolve, switch, versions
        from scripts import pipeline_qwen3, train_qwen3

        db = self.root / "pipeline.sqlite"
        parent = self.root / "parent"
        train_qwen3.main(["--model", str(self.base), "--output", str(parent),
                          "--register", "initial", "--registry", str(db)])
        switch("initial", db)
        incoming = self.root / "incoming"
        (incoming / "sft").mkdir(parents=True)
        path = incoming / "sft/train.jsonl"
        suite = self.root / "suite.yaml"
        settings = yaml.safe_load(Path("configs/evaluation/flink_holdout_v1.yaml").read_text())
        suite.write_text(yaml.safe_dump(settings))
        path.write_text(json.dumps(dict(prompt=settings["cases"][0]["prompt"], response="A")))

        def run(name, *options):
            return pipeline_qwen3.main([name, "--incoming", str(incoming), "--output", str(self.root / name),
                                        "--registry", str(db), "--suite", str(suite),
                                        "--max-new-tokens", "2", *options])

        def status(name):
            return json.loads((self.root / name / "pipeline.json").read_text())["status"]

        with self.assertRaises(SystemExit):
            run("overlap")
        self.assertEqual(status("overlap"), "failed")
        self.assertNotIn("overlap", versions(db))
        path.write_text(json.dumps(dict(prompt="Q", response="A")))
        self.assertEqual(run("weak", "--activate-on-pass"), 1)
        self.assertEqual(status("weak"), "rejected")
        self.assertEqual(resolve("@active", db), str(parent))
        self.assertTrue((self.root / "weak/benchmark.json").is_file())
        settings["thresholds"].update(min_domain_pass=0, min_keypoint_recall=0,
                                      max_risk_rate=1, max_general_drop=1)
        suite.write_text(yaml.safe_dump(settings))
        self.assertEqual(run("staged"), 0)
        self.assertEqual(status("staged"), "passed")
        self.assertEqual(resolve("@active", db), str(parent))
        self.assertEqual(run("ready", "--activate-on-pass"), 0)
        self.assertEqual(status("ready"), "activated")
        self.assertEqual(resolve("@active", db), str(self.root / "ready/model"))
        self.assertEqual(versions(db)["ready"]["parent"], "initial")
        self.assertEqual(switch(registry=db), "initial")

        benchmark = pipeline_qwen3.benchmark_qwen3.main

        def concurrent_switch(argv):
            switch("staged", db)
            benchmark(argv)

        with patch.object(pipeline_qwen3.benchmark_qwen3, "main", concurrent_switch):
            with self.assertRaises(SystemExit):
                run("stale", "--activate-on-pass")
        self.assertEqual(status("stale"), "failed")
        report = json.loads((self.root / "stale/benchmark.json").read_text())
        self.assertEqual(report["baseline"]["path"], str(parent))
        self.assertEqual(resolve("@active", db), str(self.root / "staged/model"))

    def test_batched_qa_generation(self):
        from scripts.generate_flink_qa import questions

        model = AutoModel.from_pretrained(self.base)
        answers = questions(model, ["A", "A B Q"])
        self.assertEqual(len(answers), 2)
        self.assertTrue(all(answer.startswith("Flink 中，") for answer in answers))

    def test_replay_pilot(self):
        from unittest.mock import patch
        from minillm.data.snapshots import create
        from scripts.experiment_flink import main, plan

        root, output = self.root / "snapshot", self.root / "pilot"
        create(DATA, root)
        data, test = plan(root, 42)
        self.assertEqual(data["new"], [r for i, r in enumerate(data["replay"]) if i % 3 != 2])
        self.assertTrue(all(r in data["sft"] for r in data["replay"][2::3]))
        self.assertTrue(all(r not in data["sft"] for r in data["new"]))
        held = {r["source"] for r in test}
        self.assertFalse(any(r["source"] in held for rows in data.values() for r in rows))
        with patch("sys.argv", ["experiment_flink.py", "--model", str(self.base),
                                "--dataset", str(root), "--output", str(output)]):
            main()
        report = json.loads((output / "report.json").read_text())
        self.assertEqual(list(report["results"]), ["base", "cpt", "sft", "new", "replay"])
        for stage, result in report["results"].items():
            self.assertEqual(len(result["examples"]), 17)
            if stage != "base":
                self.assertTrue((output / stage / "adapter_model.safetensors").exists())

    def test_local_model(self):
        temp, base, out = self.root, self.base, self.root / "out"
        model = AutoModel.from_pretrained(base)
        self.assertEqual(model.example(("Q", "A"), True), ([2, 2, 3], [-100, 3, 1]))
        trainer = Trainer(model)
        qa = Path(temp) / "qa.jsonl"
        qa.write_text('{"prompt":"Q","response":"A"}')
        trainer.sft(qa, use_lora=True)
        pair = Path(temp) / "pair.jsonl"
        pair.write_text('{"prompt":"Q","chosen":"A","rejected":"B"}')
        self.assertAlmostEqual(trainer.dpo(pair), 0.693147, places=5)
        trainer.save(out)
        llm = LLM(out)
        x = torch.tensor([[2, 2]])
        torch.testing.assert_close(model.eval()(x), llm.model(x))
        self.assertEqual(llm.generate("Q", max_new_tokens=3),
                         llm.generate("Q", max_new_tokens=3, use_cache=False))
        self.assertGreater(evaluate(llm.model, qa, 3)["answer_loss"], 0)

    def test_resume(self):
        root, base = self.root, self.base
        from minillm.training.qwen_run import run

        for stage, row in (("cpt", {"text": "A B"}),
                           ("sft", {"prompt": "Q", "response": "A"}),
                           ("dpo", {"prompt": "Q", "chosen": "A", "rejected": "B"})):
            folder = root / stage
            folder.mkdir()
            for split in ("train", "validation", "test"):
                (folder / f"{split}.jsonl").write_text((json.dumps(row) + "\n") * 3)
        opts = dict(epochs=2, batch_size=1, lr=0.002, use_lora=True, rank=2, alpha=4,
                    gradient_accumulation_steps=2, scheduler="cosine", warmup_steps=1,
                    gradient_checkpointing=True, eval_steps=2)
        cfg = dict(dataset=str(root), training=opts)

        def train(name, resume=False, stop=None):
            folder = root / name
            folder.mkdir(exist_ok=True)
            torch.manual_seed(123)
            model = AutoModel.from_pretrained(base)
            report = dict(config=cfg, base=str(base), cpt=True, dpo=True)
            return run(model, report, folder, resume=resume, stop_after=stop)

        self.assertTrue(train("full"))
        self.assertFalse(train("split", stop=1))
        with (root / "split/train.jsonl").open("a") as stream:
            stream.write("partial record")
        self.assertFalse(train("split", True, 4))
        self.assertFalse(train("split", True, 7))
        self.assertFalse(train("split", True, 9))
        self.assertTrue(train("split", True))
        full, split = [torch.load(root / name / "latest.pt", weights_only=True)
                       for name in ("full", "split")]
        self.assertEqual(full["report"], split["report"])
        self.assertEqual(split["step"], 10)
        for key, weight in full["weights"].items():
            torch.testing.assert_close(weight, split["weights"][key], rtol=0, atol=0)
        self.assertEqual((root / "full/train.jsonl").read_bytes(), (root / "split/train.jsonl").read_bytes())
        opts["lr"] *= 2
        with self.assertRaisesRegex(ValueError, "配置"):
            train("split", True)

    def test_batch_benchmark(self):
        from scripts.benchmark_qwen3 import main
        from minillm.evaluation.suite import score_answers, load_suite

        out = self.root / "comparison.json"
        suite = Path("configs/evaluation/flink_extra_v1.yaml")
        main([str(self.base), "--baseline", str(self.base), "--suite", str(suite),
              "--output", str(out), "--max-new-tokens", "2", "--batch-suite"])
        report = json.loads(out.read_text())
        self.assertTrue(report["batch_suite"])
        self.assertEqual(report["baseline"], report["candidate"])
        answers = [r["answer"] for r in report["candidate"]["examples"]]
        replay = score_answers(load_suite(suite)["cases"], answers)
        self.assertEqual(report["candidate"]["scores"], replay["scores"])

    def test_cpt_only_resume(self):
        from scripts.train_qwen3 import main

        root = self.root / "data"
        (root / "sft").mkdir(parents=True)
        for split in ("validation", "test"):
            shutil.copy(DATA / f"sft/{split}.jsonl", root / "sft")
        shards = root / "cpt/train"
        shards.mkdir(parents=True)
        for i, size in enumerate((3, 2)):
            (shards / f"{i}.jsonl").write_text('{"text":"A B"}\n' * size)
        cfg = yaml.safe_load(Path("configs/training/flink-cpt.yaml").read_text())
        out = self.root / "run"
        cfg.update(dataset=str(root), model=str(self.base), output=str(out), threads=1, max_new_tokens=2)
        config = self.root / "config.yaml"
        config.write_text(yaml.safe_dump(cfg))
        args = ["--config", str(config), "--cpt-only"]
        for other in (["--dpo"], ["--cpt"], ["--incremental-from", "old"]):
            with self.assertRaises(SystemExit):
                main(args + other)
        main(args + ["--stop-after", "1"])
        main(args + ["--resume"])
        report = json.loads((out / "metrics.json").read_text())
        self.assertEqual(report["step"], 2)
        self.assertTrue(report["cpt_only"])
        self.assertIn("cpt_loss", report)
        self.assertNotIn("train_loss", report)
        self.assertIn("after_test", report)
        self.assertEqual(report["best"]["stage"], "cpt")
        self.assertEqual([json.loads(line)["stage"] for line in
                          (out / "train.jsonl").read_text().splitlines()], ["cpt", "cpt"])

    def test_training_cli(self):
        from unittest.mock import patch
        from scripts.train_qwen3 import main

        out = self.root / "run"
        args = ["train_qwen3.py", "--model", str(self.base), "--output", str(out)]
        with patch("sys.argv", args + ["--stop-after", "1"]):
            main()
        self.assertTrue((out / "latest.pt").exists())
        with patch("sys.argv", args + ["--resume"]):
            main()
        report = json.loads((out / "metrics.json").read_text())
        self.assertEqual(report["step"], 13)
        self.assertIn("after_test", report)
        self.assertTrue((out / "best/adapter_model.safetensors").exists())

    @unittest.skipUnless(torch.distributed.is_gloo_available(), "需要 Gloo")
    def test_distributed_cli(self):
        import socket
        import subprocess
        import sys

        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
        except PermissionError:
            self.skipTest("Gloo 需要本地 socket 通信权限")

        cfg = yaml.safe_load(Path("configs/training/qwen3.yaml").read_text())
        cfg.update(model=str(self.base), dataset=str(self.root), threads=1, max_new_tokens=2)
        cfg["training"].update(batch_size=1, gradient_accumulation_steps=2,
                               gradient_checkpointing=True, eval_steps=1, shuffle_buffer=3)
        config = self.root / "config.yaml"
        config.write_text(yaml.safe_dump(cfg))
        for stage, row in (("cpt", {"text": "A B"}),
                           ("sft", {"prompt": "Q", "response": "A"}),
                           ("dpo", {"prompt": "Q", "chosen": "A", "rejected": "B"})):
            folder = self.root / stage
            folder.mkdir()
            rows = [dict(row) for _ in range(5)]
            if stage == "sft":
                rows[1]["response"] = "B A B"
            (folder / "train").mkdir()
            for name, subset in (("train/a", rows[:2]), ("train/b", rows[2:]),
                                 ("validation", rows), ("test", rows)):
                (folder / f"{name}.jsonl").write_text("\n".join(map(json.dumps, subset)))

        def launch(name, *args):
            subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                            "--nproc-per-node=2", "scripts/train_qwen3.py", "--config", str(config),
                            "--cpt", "--dpo", "--output", str(self.root / name), *args],
                           check=True, timeout=100)

        launch("full")
        monitor = ["--tensorboard"] if importlib.util.find_spec("tensorboard") else []
        launch("split", "--stop-after", "5", *monitor)
        launch("split", "--resume", *monitor)
        if monitor:
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

            events = self.root / "split/tensorboard"
            self.assertEqual(len(list(events.glob("events.out.tfevents.*"))), 2)
            data = EventAccumulator(str(events)).Reload()
            self.assertEqual([x.step for x in data.Scalars("train/lr")], list(range(1, 7)))
            self.assertEqual([x.step for x in data.Scalars("cpt/loss")], [1, 2])
        full, split = [torch.load(self.root / name / "latest.pt", weights_only=True)
                       for name in ("full", "split")]
        self.assertEqual(len(split["rank_rng"]), 2)
        self.assertEqual(split["step"], 6)
        self.assertEqual(split["report"], full["report"])
        for key, weight in full["weights"].items():
            torch.testing.assert_close(weight, split["weights"][key], rtol=0, atol=0)
        self.assertEqual(len((self.root / "split/train.jsonl").read_text().splitlines()), 6)

        # Compare against a single worker with the same effective batch size.
        from unittest.mock import patch
        from scripts.train_qwen3 import main

        cfg["training"]["gradient_accumulation_steps"] = 4
        config.write_text(yaml.safe_dump(cfg))
        with patch("sys.argv", ["train_qwen3.py", "--config", str(config), "--cpt", "--dpo",
                                "--output", str(self.root / "single")]):
            main()
        single = torch.load(self.root / "single/latest.pt", weights_only=True)
        for key, weight in full["weights"].items():
            torch.testing.assert_close(weight, single["weights"][key], atol=1e-6, rtol=1e-5)

    @unittest.skipUnless(importlib.util.find_spec("tensorboard"), "需要 tensorboard")
    def test_tensorboard_resume(self):
        from unittest.mock import patch
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        from torch.utils.tensorboard import SummaryWriter
        from scripts.train_qwen3 import main

        out = self.root / "monitored"
        args = ["train_qwen3.py", "--model", str(self.base), "--output", str(out),
                "--tensorboard", "--dpo"]
        with patch("sys.argv", args + ["--stop-after", "2"]):
            main()
        events = out / "tensorboard"
        with SummaryWriter(str(events)) as writer:
            writer.add_scalar("sft/loss", 999, 3)
        with patch("sys.argv", args + ["--resume"]):
            main()
        data = EventAccumulator(str(events)).Reload()
        self.assertEqual([x.step for x in data.Scalars("sft/loss")], list(range(1, 14)))
        self.assertLess(data.Scalars("sft/loss")[2].value, 999)
        self.assertEqual([x.step for x in data.Scalars("dpo/loss")], list(range(14, 20)))
        self.assertEqual([x.step for x in data.Scalars("validation/answer_loss")], [10, 13, 19])
        for tag in ("train/lr", "train/grad_norm", "speed/samples_per_sec"):
            self.assertEqual(len(data.Scalars(tag)), 19)
        self.assertEqual(data.Scalars("progress/stage_eta_seconds")[-1].value, 0)
        self.assertNotIn("memory/rank0_peak_mib", data.Tags()["scalars"])

    def test_incremental_cli(self):
        from unittest.mock import patch
        from scripts.train_qwen3 import main
        from minillm.data.incremental import retention

        def launch(*args):
            with patch("sys.argv", ["train_qwen3.py", *map(str, args)]):
                main()

        previous = self.root / "previous"
        launch("--model", self.base, "--output", previous)
        old = (previous / "adapter_model.safetensors").read_bytes()
        incoming = self.root / "incoming"
        folder = incoming / "sft/train"
        folder.mkdir(parents=True)
        duplicate = (DATA / "sft/train.jsonl").read_text().splitlines()[0]
        new = json.dumps(dict(prompt="Q", response="A"))
        (folder / "a.jsonl").write_text(duplicate + "\n" + new)
        (folder / "b.jsonl").write_text(new)
        output = self.root / "v2"
        args = ["--incremental-from", previous, "--incoming", incoming, "--output", output,
                "--replay-ratio", "2"]
        launch(*args, "--stop-after", "1")
        (folder / "b.jsonl").write_text(json.dumps(dict(prompt="B", response="Q")))
        launch(*args, "--resume")
        report = json.loads((output / "metrics.json").read_text())
        self.assertEqual(report["incremental"]["counts"]["sft"],
                         dict(added=1, duplicates=2, replay=2))
        self.assertEqual(report["retention"], retention(report))
        self.assertEqual(report["before_test"], json.loads((previous / "metrics.json").read_text())["after_test"])
        self.assertEqual(old, (previous / "adapter_model.safetensors").read_bytes())
        next_args = ["--incremental-from", output, "--incoming", incoming]
        launch(*next_args, "--output", self.root / "v3", "--replay-ratio", "0")
        info = json.loads((self.root / "v3/update/manifest.json").read_text())
        self.assertEqual(info["counts"]["sft"], dict(added=1, duplicates=2, replay=0))
        with self.assertRaisesRegex(ValueError, "没有新增"):
            launch("--incremental-from", self.root / "v3", "--incoming", incoming,
                   "--output", self.root / "empty")
        (folder / "b.jsonl").write_text((DATA / "sft/test.jsonl").read_text())
        with self.assertRaisesRegex(ValueError, "保留集"):
            launch(*next_args, "--output", self.root / "leaked")

    def test_incremental_cpt_and_dpo(self):
        from minillm.data.incremental import prepare, retention

        parent = self.root / "parent"
        parent.mkdir()
        (parent / "adapter_config.json").touch()
        (parent / "metrics.json").write_text(json.dumps(dict(
            config=dict(dataset=str(DATA)), cpt=True, dpo=True, after_test={})))
        incoming = self.root / "delta"
        for stage, row in (("cpt", dict(text="new text")),
                           ("dpo", dict(prompt="new prompt", chosen="A", rejected="B"))):
            folder = incoming / stage
            folder.mkdir(parents=True)
            (folder / "train.jsonl").write_text(json.dumps(row))
        info = prepare(parent, incoming, self.root, ["cpt", "sft", "dpo"], 1, 42)
        self.assertEqual(info["stages"], ["cpt", "dpo"])
        for stage in info["stages"]:
            self.assertEqual(info["counts"][stage], dict(added=1, duplicates=0, replay=1))
        self.assertTrue(retention(dict(before_test=dict(answer_loss=1, exact_match=1),
                                       after_test=dict(answer_loss=1, exact_match=0)))["regression"])

    def test_versioned_training_and_rollback(self):
        from unittest.mock import patch
        from minillm.registry import resolve, select, switch, versions
        from scripts.train_qwen3 import main

        db = self.root / "models.sqlite"
        def train(name, *options):
            args = ["train_qwen3.py", "--registry", str(db), "--register", name,
                    "--output", str(self.root / name), *options]
            with patch("sys.argv", args):
                main()

        from minillm.data.snapshots import create
        snapshot = self.root / "dataset"
        version = create(DATA, snapshot)["version"]
        cfg = yaml.safe_load(Path("configs/training/qwen3.yaml").read_text())
        cfg["dataset"] = str(snapshot)
        config = self.root / "snapshot.yaml"
        config.write_text(yaml.safe_dump(cfg))
        train("v1", "--model", str(self.base), "--config", str(config))
        self.assertEqual(versions(db)["v1"]["snapshot"]["version"], version)
        switch("v1", db)
        path = self.root / "incoming/sft"
        path.mkdir(parents=True)
        (path / "train.jsonl").write_text('{"prompt":"Q","response":"B"}')
        delta = self.root / "delta"
        incoming = create(path.parent, delta)["version"]
        train("v2", "--incremental-from", "@active", "--incoming", str(delta))
        entries = versions(db)
        self.assertEqual(entries["v2"]["snapshot"]["version"], incoming)
        self.assertEqual(entries["v2"]["parent_dataset"], entries["v1"]["dataset_version"])
        self.assertNotEqual(entries["v1"]["dataset_version"], entries["v2"]["dataset_version"])
        self.assertEqual(versions(db)["v2"]["parent"], "v1")
        self.assertEqual(resolve("@active", db), str(self.root / "v1"))
        self.assertEqual(len(select([], db)), 2)
        switch("v2", db)
        self.assertEqual(resolve("@active", db), str(self.root / "v2"))
        self.assertEqual(switch(registry=db), "v1")
        model = AutoModel.from_pretrained(resolve("@active", db))
        original = AutoModel.from_pretrained(self.root / "v1")
        tokens = torch.tensor([[2, 2]])
        torch.testing.assert_close(model(tokens), original(tokens))
