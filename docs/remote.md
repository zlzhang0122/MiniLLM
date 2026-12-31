# 远程任务管理与多机训练

单个任务能放进一台机器时，可以用 `minillm-remote place` 比较几台机器的队列和资源，再选一台提交。
同一任务需要多台机器联合训练时，在各节点用 `torchrun` 启动固定规模的进程组。两种方式都写入 MiniLLM 任务状态和监控指标。

## 启动管理 API

客户端和服务端均安装 `python -m pip install -e '.[api]'`。在服务端仓库根目录运行
`minillm-api --new-token`，为每位调用者分别生成随机令牌。将输出的 `token` 保存在客户端的密钥管理器中，
将对应的 `sha256` 写入服务端的 `outputs/policy.json`。以下配置中的两个摘要需要分别替换。

```json
{
  "users": {
    "monitor": {"role": "viewer", "sha256": "替换为第一个令牌的 64 位十六进制摘要"},
    "agent": {"role": "trainer", "sha256": "替换为第二个令牌的 64 位十六进制摘要"}
  },
  "max_world_size": 2,
  "models": {"mini": "configs/model/mini.yaml"},
  "datasets": {"demo": "data/sft/demo.jsonl"},
  "configs": {}
}
```

```bash
minillm-api --policy outputs/policy.json --root outputs/api --port 8090
```

策略在启动时载入。移除用户或更新令牌后重启管理 API。相对路径以服务端启动目录为准。
只配置可信模型、数据和 YAML。可在策略中使用已注册的 `@版本名`。蒸馏的 teacher 使用 models 别名。
Qwen3 需要同时配置 configs、models、datasets，并在调用时显式传入三个别名。
推理服务启动需要模型目录或已注册版本。未配置所需别名的工具不会出现在列表中。

| 角色 | 可用操作 |
| --- | --- |
| viewer | 查询插件、资源、队列、任务、指标、日志、诊断、服务状态、目标报告和编排进度 |
| trainer | 继承 viewer，增加数据校验，训练、蒸馏、Qwen3 提交和暂停、恢复、取消 |
| operator | 继承 trainer，增加并发上限、排队优先级、推理服务启停、工作流与 DAG 提交和恢复、实验、目标训练和评测 |

默认未配置租户时，所有用户共享任务、日志和服务，trainer 能控制其他用户的任务。不同信任域应使用独立的系统账号、
目录和服务实例。管理 API 只监听 127.0.0.1，供受信任的团队内使用。推理服务有独立的本机端口，
其生成接口不经过管理 API 鉴权。请勿将任一端口直接发布到公网。

- `--root` 下的 jobs 和 services 分别保存任务和推理服务。查询同一队列的本地 CLI 需传 `--jobs-dir outputs/api/jobs`。
- `audit.jsonl` 记录时间、请求 ID、用户、工具、合法任务名和结果状态。通过初步检查的调用在执行前记录
  accepted，完成后以相同 ID 记录 HTTP 状态码。日志不保存令牌和请求正文。
- 单次请求正文上限为 64 KiB。max_world_size 默认 1，限制每个远程提交的训练进程数。队列默认不限制并发，
  可在开放访问前执行 `minillm queue configure --jobs-dir outputs/api/jobs --max-running 1`。
  进程、内存、磁盘等硬性配额仍需由宿主环境设置。

## 浏览器控制台

按上文启动管理 API 后，打开 [本机控制台](http://127.0.0.1:8090/)。
使用 SSH 端口转发时，改用本机映射端口。登录时输入生成令牌时返回的原始 token，
策略文件中的 sha256 仅供服务端验证。令牌仅由当前页面持有，刷新页面或退出登录后需要重新输入。
页面和脚本由管理 API 提供，无需另装前端依赖。

| 页面 | 可用操作 |
| --- | --- |
| 训练总览 | 查看训练与排队数量、最近 200 步损失、吞吐量、剩余时间、GPU 预约、租户配额和推理服务 |
| 训练任务 | 按状态筛选，点击任务名查看指标和最近 30 条事件日志。trainer 和 operator 可以暂停、恢复或取消任务，恢复工作流需要 operator |
| 模型版本 | 查看版本、别名和激活状态。开启手动切换后，operator 可以激活版本或回滚 |
| 实验排名 | 选择实验，比较参数、主指标、排名及发布结果 |
| 工作流 | 选择 DAG，查看依赖关系、条件、模型来源和节点状态，点击任务名查看训练详情 |

默认每 5 秒刷新，后台标签页、确认对话框和展开的日志会暂停自动刷新。
浏览器通过带令牌的 `GET /v1/dashboard` 读取当前工作区摘要，指标、日志和操作走 `POST /v1/call`，
沿用管理 API 的鉴权和审计机制。首页和静态文件无需令牌，不包含工作区数据。

**数据目录**　未配置租户时，服务读取 `<root>/jobs`、`<root>/services` 及启动目录下的
`outputs/registry.sqlite`。例如使用默认根目录时，在本地执行以下命令，随后可在控制台查看 DAG。
若要查看本地 CLI 默认的 `outputs/jobs`，启动 API 时传 `--root outputs`，并确认这些记录适合所有已授权账号查看。

```bash
minillm dag submit --dag-id demo --recipe configs/workflows/dag.yaml --jobs-dir outputs/api/jobs --json
minillm experiment submit --experiment-id search --recipe configs/workflows/search.yaml --jobs-dir outputs/api/jobs --json
```

启用多租户时，命令应使用 `--jobs-dir <root>/tenants/<租户名>/jobs` 和
`--registry <root>/tenants/<租户名>/registry.sqlite`。实验和 DAG 也可通过远程工具提交。

**手动切换**　默认关闭。单工作区在策略顶层设置 `"allow_model_switch": true`，多租户模式在指定租户的
配置对象内设置，重启 API 后生效。该选项向 operator 开放 `model_activate` 和 `model_rollback`，
可直接切换已注册版本，不会运行工作流的质量门槛检查。启用 `--follow-active` 的服务会跟随切换。

## 多租户与资源配额

需要在同一管理 API 内按团队隔离任务时，可使用以下策略。替换令牌摘要后按上文方式启动。
每位用户都必须绑定一个已定义的租户。服务端根据令牌选择租户，客户端不能指定租户或存储目录。
角色权限在所属租户内生效，同租户成员共享任务和服务。

```json
{
  "users": {
    "alice": {"tenant": "research", "role": "operator", "sha256": "替换为第一个摘要"},
    "bob": {"tenant": "demo", "role": "trainer", "sha256": "替换为第二个摘要"}
  },
  "max_world_size": 2,
  "tenants": {
    "research": {
      "max_running": 2, "max_gpus": 1,
      "models": {"mini": "configs/model/mini.yaml"},
      "datasets": {"demo": "data/sft/demo.jsonl"},
      "recipes": {"demo": "configs/workflows/demo.yaml"}
    },
    "demo": {
      "max_running": 1, "max_gpus": 0,
      "models": {"mini": "configs/model/mini.yaml"},
      "datasets": {"demo": "data/sft/demo.jsonl"}
    }
  }
}
```

- 在每个租户内配置 models、datasets、configs、recipes 别名。租户不继承顶层别名。
  本例显式共享了演示输入文件。工作流配方可直接引用本地文件，需由管理员审核。
  各租户在 `<root>/tenants/<租户名>/` 下独立保存 jobs、services、datasets 和 registry.sqlite，
  可以使用相同的任务名。旧目录不会自动迁移。根目录的 audit.jsonl 记录已认证请求的租户名。
- `max_running` 限制并发训练任务数，必须是正整数。operator 可以通过 queue_configure 调低上限，
  不能设置为无限制或超过配额。`max_world_size` 仍限制单个任务的进程数。
- `max_gpus` 是训练和常驻推理合计可同时预约的 GPU 数，可为 0。CPU 租户请显式指定 cpu，
  auto 在有可见 GPU 时会请求 GPU。单个任务超过配额时提交被拒，临时不足时训练队列显示
  `gpu_quota`，推理服务保持 starting。不同租户共享 `<root>/jobs/.devices` 下的物理设备锁。
  调低配额不抢占现有任务。已排队且单次需求超过新配额的任务需取消后调整参数重新提交。
- 调用 `resource_list` 查看 `data.usage` 中的租户、上限、当前预约卡数 reserved_gpus、各状态的任务和
  服务数量，以及现存任务最新全局步数之和 training_steps。gpus 字段仍反映整台机器的预约情况。
  统计基于当前保留的记录，不计算历史 GPU 卡时或费用。
- 隔离范围为管理 API 和协作式本地调度。拥有宿主文件访问权限的用户、直接访问推理端口的客户端、
  外部 torchrun 和 Slurm 作业不受这套租户访问控制约束。

## 远程编排与目标训练

管理员可在策略顶层或对应租户中加入以下字段。配方和嵌套引用由服务端维护，应检查数据来源与发布权限。
普通工作流、实验和 DAG 中的 `promote` 可以激活模型，仅给需要发布权限的 operator 配置此类配方。
目标配方只允许 evaluate 或 compare。

```json
{
  "dags": {"daily": "configs/workflows/dag.yaml"},
  "experiments": {"grid": "configs/workflows/search.yaml"},
  "goals": {"search": "configs/workflows/search.yaml"},
  "suites": {"validation": "configs/evaluation/flink.yaml"}
}
```

- operator 使用 `dag_submit`、`experiment_submit`、`goal_submit`，分别从 dags、experiments、goals
  选择 recipe 别名。先预览，再带原参数和返回的 plan_hash 提交。所有子任务继承 max_world_size 限制和租户目录。
  operator 还可以调用 `dag_resume`、`goal_pause`、`goal_resume`。恢复时检查原训练上下文与服务端设置是否一致。
- `evaluation_run` 和 `evaluation_compare` 仅对 operator 开放。显式指定 suites 中的 suite 别名和 models
  中的 model 别名，对比时也要传 models 中的 baseline 别名。请使用可加载的权重目录或注册版本。
  返回完整报告，不接受客户端输出路径。
- 所有角色均可使用 `task_list`、`task_events`、`dag_status`、`experiment_status`、`goal_status` 和 `goal_report`。
  远程错误包含 `error.type` 与 `error.message`。任务本身的结果请检查 `data.status`。

```bash
minillm-remote call --port 18090 <<'JSON'
{"name":"goal_submit","arguments":{"goal_id":"daily","recipe":"search","target_score":0.85,"max_experiments":3,"dry_run":true}}
JSON

minillm-remote query --port 18090 --port 18091 <<'JSON'
{"name":"task_list","arguments":{"kind":"goal"}}
JSON
```

`query` 使用同一个 MINILLM_TOKEN 并发请求多个本地转发端口，按端口返回 data 或 error。它只接受只读查询。
写操作用 `call --port` 明确选择一个节点。各节点保留自己的任务目录，查询结果不做跨节点去重。

## 开放自动化工作流

管理员可在策略顶层增加 `"recipes": {"demo": "configs/workflows/demo.yaml"}`，重启后 operator
可以调用 `workflow_submit`。训练输入和题集来自服务端配方，路径以服务端启动目录为准。
配方直接指定本地资源，独立于 models 和 datasets 别名，需由管理员审核并限制写权限。
工作流使用所属租户的注册表，未启用租户时使用服务端默认注册表。promote 模式可能切换该注册表的激活版本。
max_world_size 同样约束配方内的训练进程数。未配置 recipes 时不提供提交工具。

```json
{"name":"workflow_submit","arguments":{"job_id":"flow-01","recipe":"demo","dry_run":true}}
```

将 dry_run 改为 false 并传入返回的 plan_hash 正式提交。使用 job_status 读取训练和工作流状态。
trainer 可暂停或取消训练，恢复工作流任务需要 operator 权限。更多细节见[工作流说明](../README.md#agent-自动化训练工作流)。

## 从 Agent 提交任务

在客户端通过 SSH 建立隧道。多个节点分别使用不同的本地端口，下面两条命令可在不同终端运行。

```bash
ssh -N -L 127.0.0.1:18090:127.0.0.1:8090 user@node-a
ssh -N -L 127.0.0.1:18091:127.0.0.1:8090 user@node-b
```

在另一终端读取令牌，发现角色可用的工具并预览任务。只有一个节点时省略第二个端口。
同一次选址使用同一令牌，各节点需配置相应用户和一致的别名含义。

```bash
read -rs MINILLM_TOKEN
export MINILLM_TOKEN
minillm-remote tools --port 18090
minillm-remote place --port 18090 --port 18091 <<'JSON'
{"name":"train_submit","arguments":{"job_id":"demo-01","model":"mini","dataset":"demo","device":"auto","dry_run":true}}
JSON
```

place 只做预览。它跳过无法访问或无法生成计划的节点，优先选择并发和设备有空位的节点，
auto 模式下再优先考虑 GPU，随后比较排队数、运行数和空闲 GPU 数。返回的 `data.errors` 列出失败节点。
选址不预留设备，各节点有独立的任务名空间。确认 `data.preview.plan` 后，使用返回的 `data.port`
和 `data.preview.plan_hash` 提交。下例假设选中 18090。

```bash
minillm-remote call --port 18090 <<'JSON'
{"name":"train_submit","arguments":{"job_id":"demo-01","model":"mini","dataset":"demo","device":"auto","plan_hash":"替换为预览摘要"}}
JSON
minillm-remote call --port 18090 <<'JSON'
{"name":"job_status","arguments":{"job_id":"demo-01"}}
JSON
unset MINILLM_TOKEN
```

正式提交在后台执行。超时后先在原节点查状态，同节点同任务名和摘要可幂等重试。
计划摘要校验输入和计划的一致性，不包含主机身份。请保存所选节点与任务名，避免在其他节点重复执行。

也可直接发送带 `Authorization: Bearer <token>` 的 HTTP 请求。用 `GET /v1/tools` 获取工具及输入 Schema，
用 `POST /v1/call` 发送上述 JSON。检查响应中的 success、data 或 error.message。
401 表示令牌无效，403 表示工具不可用或角色无权限，400 表示参数或计划错误，413 表示正文超限。

## 多机 DDP 训练

在可信私网内预先分配设备，所有节点安装相同版本的 MiniLLM 和 PyTorch，使用同一绝对路径挂载支持
POSIX 文件锁与原子重命名的共享任务目录。各节点进程数必须相同。torchrun 任务绕过本地队列和 GPU 锁，
由外部调度器分配独占资源。当前入口支持 MiniLLM 字节模型的预训练、SFT、LoRA 和蒸馏。

下面在两台各有两张 GPU 的机器上运行同一命令。分别设置 NODE_RANK 为 0 和 1，
将 node-a 换成各节点可访问的主机名。每个进程用本机 LOCAL_RANK 对应的可见 GPU，
只有全局 rank 0 读取原始输入、创建共享快照、写指标和发布模型。

```bash
torchrun --nnodes=2 --nproc-per-node=2 --node-rank="$NODE_RANK" \
  --master-addr=node-a --master-port=29500 -m minillm.torchrun train \
  --device cuda --job-id ddp-demo --jobs-dir /shared/jobs \
  --model configs/model/mini.yaml --dataset data/sft/demo.jsonl --lora --save-every 10
```

训练参数沿用 `train submit` 或 `distill submit`。进程数由 torchrun 决定，无需指定 world-size。
CPU 测试可用 `torchrun --standalone --nproc-per-node=2 -m minillm.torchrun train --device cpu`
并附上任务、模型和数据参数。用普通 CLI 查询和控制任务。

```bash
minillm job status --job-id ddp-demo --jobs-dir /shared/jobs --json
minillm job pause --job-id ddp-demo --jobs-dir /shared/jobs --json
```

等待任务进入 paused 且原进程组退出后，在每台机器用相同节点布局、设备类型和任务目录续训。

```bash
torchrun --nnodes=2 --nproc-per-node=2 --node-rank="$NODE_RANK" \
  --master-addr=node-a --master-port=29500 -m minillm.torchrun resume \
  --device cuda --job-id ddp-demo --jobs-dir /shared/jobs
```

管理 API 无法代为启动跨机进程组。若需通过 API 查看或暂停这些任务，可令其 jobs 目录对应上述共享目录，
并确保本地队列不会分配已被外部调度器占用的设备。

## 通过 Slurm 一次启动多机任务

在安装了 srun 的提交机使用 `minillm-slurm` 或 `python -m minillm.slurm`。
计算节点需要 Bash、scontrol、相同绝对路径的 Python 环境和共享工作目录，并满足上面的多机 DDP 条件。
在可用的 Slurm 分区中执行以下预览，将 gpu 换成实际分区名。

```bash
python -m minillm.slurm --nodes 2 --nproc-per-node 2 --partition gpu --dry-run \
  train --device cuda --job-id slurm-demo --jobs-dir /shared/jobs \
  --model configs/model/mini.yaml --dataset data/sft/demo.jsonl --lora --save-every 10
```

预览只检查命令参数并输出 JSON 启动计划，不检查文件、分区或资源可用性。
去掉 `--dry-run` 后前台执行 srun。Slurm 选取节点，每个节点运行一个 torchrun，
申请与本地进程数相同的 CPU 核数，cuda 模式还申请同等数量的 GPU。示例共启动 4 个训练进程。
主节点取自本次作业步的节点列表首项，默认端口 29500，可用 `--master-port` 指定其他空闲端口。
任一节点启动器异常退出时，srun 终止其他任务。排队期间通过 Slurm 查询或取消，
训练开始后可用上面的 MiniLLM 命令查看状态、暂停或取消。

等待暂停完成并释放资源后，使用相同进程布局续训。

```bash
python -m minillm.slurm --nodes 2 --nproc-per-node 2 --partition gpu \
  resume --device cuda --job-id slurm-demo --jobs-dir /shared/jobs
```

蒸馏时把 train 换成 distill 并提供 `--teacher`。

## 分布式训练故障恢复

固定规模训练可通过 `--max-restarts` 限制工作进程组的重启次数。默认 0，保持手动续训行为。
以下示例在本机用两个 CPU 进程训练，每 10 步保存一次检查点，最多允许重启两次。

```bash
torchrun --standalone --nproc-per-node=2 --max-restarts=2 -m minillm.torchrun train \
  --device cpu --job-id resilient-demo --jobs-dir outputs/jobs \
  --model configs/model/mini.yaml --dataset data/sft/demo.jsonl --epochs 40 --save-every 10
minillm job status --job-id resilient-demo --json
minillm job logs --job-id resilient-demo --source events --json
```

多机直接运行 torchrun 时，在每台机器的 `-m minillm.torchrun` 之前加上相同的
`--max-restarts=2 --rdzv-id=<本次启动的唯一标识>`，新启动请更换标识。
使用 Slurm 入口时只需指定重启次数，启动器会为本次作业生成各节点共用的标识。

```bash
python -m minillm.slurm --nodes 2 --nproc-per-node 2 --max-restarts 2 \
  train --device cuda --job-id resilient-ddp --jobs-dir /shared/jobs \
  --model configs/model/mini.yaml --dataset data/sft/demo.jsonl --save-every 10
```

- 训练、蒸馏和手动 resume 均可启用。启动器存活且工作进程组重建成功时，按原计划、设备类型和进程布局恢复。
  检查点会恢复模型、优化器、各进程随机数状态和数据进度，未提交的指标会被截断。
  首次保存前若进程退出，自动恢复会从完整的输入快照重新训练。已有检查点损坏时拒绝加载。
- 查看任务状态和事件日志中的 `elastic.run_id`、`restart_count`、`max_restarts`。
  重启后的 `restored_step` 为恢复所用的全局步数，0 表示从头训练。
  已暂停、已取消或成功的任务不会因工作进程重启而继续训练。
- 此功能不负责替换故障主机或重新申请 Slurm 资源。启动器退出、分配被收回或重启次数耗尽后，
  若有可用检查点，等待原进程组完全退出，再按上文的 resume 命令手动续训。
