import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from minillm import resources


class ResourceTests(unittest.TestCase):
    def test_process_lock_and_automatic_selection(self):
        def properties(index):
            return SimpleNamespace(name=f"GPU {index}", total_memory=1024, uuid=f"id-{index}")

        with tempfile.TemporaryDirectory() as tmp, patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.device_count", return_value=2), \
                patch("torch.cuda.get_device_properties", side_effect=properties):
            self.assertFalse(resources.inventory(tmp)["gpus"][0]["reserved"])
            self.assertFalse(list(Path(tmp).iterdir()))
            path = resources.lock_path(tmp, resources.gpu_info("cuda:0"))
            path.parent.mkdir()
            script = """
import fcntl, sys
with open(sys.argv[1], "a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    print("ready", flush=True)
    sys.stdin.read()
"""
            with subprocess.Popen([sys.executable, "-c", script, str(path)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True) as worker:
                try:
                    self.assertEqual(worker.stdout.readline().strip(), "ready")
                    with resources.reserve(tmp, "auto", lambda: None) as allocation:
                        self.assertEqual(allocation["device"], "cuda:1")
                        self.assertTrue(all(d["reserved"] for d in resources.inventory(tmp)["gpus"]))
                finally:
                    worker.kill()
            self.assertFalse(any(d["reserved"] for d in resources.inventory(tmp)["gpus"]))

    def test_multi_gpu_reservation(self):
        props = lambda i: SimpleNamespace(name="GPU", total_memory=1024, uuid=f"id-{i}")
        with tempfile.TemporaryDirectory() as tmp, patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.device_count", return_value=3), \
                patch("torch.distributed.is_nccl_available", return_value=True), \
                patch("torch.cuda.get_device_properties", side_effect=props):
            with self.assertRaises(ValueError):
                resources.training_devices("cuda:0", 2)
            with self.assertRaises(ValueError):
                resources.training_devices("cuda", 4)
            with resources.reserve(tmp, "cuda:1", lambda: None):
                with resources.reserve(tmp, "cuda", lambda: None, 2) as allocation:
                    self.assertEqual(allocation["devices"], ["cuda:0", "cuda:2"])
                    self.assertEqual(allocation["backend"], "nccl")
                    self.assertTrue(all(d["reserved"] for d in resources.inventory(tmp)["gpus"]))
                with patch("minillm.resources.time.sleep", side_effect=InterruptedError):
                    with self.assertRaises(InterruptedError), resources.reserve(tmp, "cuda", lambda: None, 3):
                        self.fail("partial GPU reservation")
                self.assertEqual([d["reserved"] for d in resources.inventory(tmp)["gpus"]],
                                 [False, True, False])

    def test_remapped_device_identity(self):
        props = SimpleNamespace(name="GPU", total_memory=1024)
        with patch("torch.cuda.get_device_properties", return_value=props):
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="2,0"):
                first = resources.gpu_info("cuda:0")
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0,2"):
                second = resources.gpu_info("cuda:1")
            self.assertEqual(first["id"], second["id"])
