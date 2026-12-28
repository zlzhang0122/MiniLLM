"""通过 Slurm 分配节点并在每个节点启动一个 torchrun。"""
import argparse
import json
import os
import sys
import uuid

from . import cli, torchrun


# Keep all user input in positional parameters, including model and dataset paths.
_STEP = r"""set -eu
hosts=$(scontrol show hostnames "${SLURM_STEP_NODELIST:?}")
master=${hosts%%$'\n'*}
exec "$1" -m torch.distributed.run --nnodes="$2" --nproc-per-node="$3" \
    --node-rank="${SLURM_PROCID:?}" --master-addr="${master:?}" --master-port="$4" \
    --max-restarts="$5" --rdzv-id="$6" -m minillm.torchrun "${@:7}"
"""


def launch_plan(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     epilog="后接 train、distill 或 resume 及 minillm.torchrun 参数")
    parser.add_argument("--nodes", required=True, type=cli.positive)
    parser.add_argument("--nproc-per-node", required=True, type=cli.positive)
    parser.add_argument("--master-port", type=int, default=29500)
    parser.add_argument("--partition")
    parser.add_argument("--max-restarts", type=int, default=0, help="工作进程组异常时最多自动重启次数")
    parser.add_argument("--dry-run", action="store_true", help="输出启动命令，不申请资源")
    options, rest = parser.parse_known_args(argv)
    if not 1 <= options.master_port <= 65535:
        parser.error("端口必须在 1 到 65535 之间")
    if options.max_restarts < 0:
        parser.error("--max-restarts 不能为负")
    size = options.nodes * options.nproc_per_node
    if size < 2:
        parser.error("至少需要两个训练进程")
    job = torchrun.parse_args(rest)
    if not os.path.isabs(job.jobs_dir):
        parser.error("请用 --jobs-dir 指定共享任务目录的绝对路径")
    nodes, local = str(options.nodes), str(options.nproc_per_node)
    command = ["srun", f"--nodes={nodes}", f"--ntasks={nodes}", "--ntasks-per-node=1",
               "--kill-on-bad-exit=1", f"--cpus-per-task={local}"]
    if job.device == "cuda":
        command.append(f"--gpus-per-node={local}")
    if options.partition:
        command.append(f"--partition={options.partition}")
    command.extend(["bash", "-c", _STEP, "minillm-slurm", sys.executable, nodes, local,
                    str(options.master_port), str(options.max_restarts), uuid.uuid4().hex, *rest])
    return options.dry_run, dict(job_id=job.job_id, world_size=size, max_restarts=options.max_restarts, command=command)


def main(argv=None):
    preview, plan = launch_plan(argv)
    if preview:
        print(json.dumps(plan, ensure_ascii=False))
        return
    try:
        os.execvp("srun", plan["command"])
    except OSError as exc:
        sys.exit(f"无法启动 Slurm srun: {exc}")


if __name__ == "__main__":
    main()
