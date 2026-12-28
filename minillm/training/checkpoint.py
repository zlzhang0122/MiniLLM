"""Resumable MiniLLM jobs. Only rank zero publishes checkpoint metadata."""
import math

import torch
import torch.distributed as dist

from ..data.incremental import file_digest


class Paused(Exception):
    pass


class TrainingCheckpoint:
    def __init__(self, folder, state, rank, steps_per_epoch):
        self.folder = folder
        self.state = state
        self.rank = rank
        self.spec = state["plan"]
        self.world = self.spec.get("world_size", 1)
        self.steps_per_epoch = steps_per_epoch
        self.saved = False
        self.pausing = False

    def restore(self, model, optimizer, device):
        entry = self.state.get("checkpoint")
        if not entry:
            return 1, 0, 0.0
        path = self.folder / entry["file"]
        # A worker may have spent time queued since the resume request.
        if self.rank == 0 and file_digest(path) != entry["sha256"]:
            raise ValueError("检查点摘要不匹配")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (checkpoint["plan_hash"] != self.state["plan_hash"]
                or checkpoint["global_step"] != entry["global_step"]
                or checkpoint["device_type"] != device.type):
            raise ValueError("检查点与训练计划、进度或设备类型不匹配")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        rng = checkpoint["rng"][self.rank]
        torch.set_rng_state(rng["cpu"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(rng["cuda"], device)
        epoch, offset = divmod(entry["global_step"] - 1, self.steps_per_epoch)
        return epoch + 1, offset + 1, checkpoint["total"]

    def update(self, model, optimizer, device, epoch, step, total):
        if not math.isfinite(total):
            raise ValueError("训练损失不是有限数值")
        index = (epoch - 1) * self.steps_per_epoch + step
        pause = self.rank == 0 and (index == self.spec.get("pause_after")
                                    or (self.folder / "pause").exists()
                                    or ("local_world_size" in self.spec and (self.folder / "cancel").exists()))
        if self.world > 1:
            # All ranks must agree before gathering RNG states or leaving the loop.
            flag = torch.tensor(int(pause), device=device)
            dist.broadcast(flag, src=0)
            pause = bool(flag.item())
        self.pausing = pause
        self.saved = pause or index % self.spec.get("save_every", 100) == 0
        if not self.saved:
            return
        local = {"cpu": torch.get_rng_state()}
        if device.type == "cuda":
            local["cuda"] = torch.cuda.get_rng_state(device)
        states = [local] * self.world
        if self.world > 1:
            dist.all_gather_object(states, local)
        if self.rank != 0:
            return
        payload = dict(plan_hash=self.state["plan_hash"], global_step=index, total=total,
                       model=model.state_dict(), optimizer=optimizer.state_dict(),
                       rng=states, device_type=device.type)
        path = self.folder / f"checkpoint-{index}.pt"
        tmp = self.folder / "checkpoint.tmp"
        torch.save(payload, tmp)
        tmp.replace(path)
        self.state["checkpoint"] = dict(file=path.name, global_step=index, epoch=epoch,
                                        step=step, mean_loss=total / step, steps_per_epoch=self.steps_per_epoch,
                                        sha256=file_digest(path), device_type=device.type)
