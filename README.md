# MiniLLM

在 Python 3.10+ 环境中，从仓库根目录运行以下命令。

```bash
python -m pip install -e .
python examples/train.py
python -m unittest discover -s tests
```

## 远程管理和多机训练

[部署与调用指南](docs/remote.md) 介绍了带角色授权和审计的管理 API、[多租户隔离与资源配额](docs/remote.md#多租户与资源配额)、通过 SSH 转发提交任务、
跨节点预览选址，以及通过 Slurm 一次启动多机训练和续训。也支持手动启动 torchrun 和[工作进程故障自动恢复](docs/remote.md#分布式训练故障恢复)。

启动管理 API 后，打开[浏览器控制台](http://127.0.0.1:8090/) 即可查看训练曲线、GPU 预约、
模型版本、实验排名和 DAG 依赖图。详见[控制台配置与权限](docs/remote.md#浏览器控制台)。

## Agent CLI（本地单机）

安装项目后使用 `minillm`，从仓库根目录也可用 `python -m minillm`。当前任务管理依赖 POSIX 文件锁，
面向 Linux 本地磁盘。Agent 可先列出命令，再按 JSON Schema 的 `x-cli-option` 构造参数。
布尔选项为真时只传开关。每条操作都支持末尾添加 `--json`，标准输出为单行 JSON，诊断写到标准错误。

```bash
minillm commands --json
minillm plugin list --json
minillm train submit --schema --json
minillm dataset validate --dataset data/sft/demo.jsonl --json
```

### Agent 通过 JSON 调用工具

`minillm tools --json` 一次返回所有工具的 `name`、`description` 和 `inputSchema`。
调用方将选中的名称和参数对象通过标准输入交给 `minillm call --json`，每个进程处理一次请求。
这样可以直接传递多行提示词，无需把模型生成的内容拼接成 shell 命令。

```bash
minillm tools --json
minillm call --json <<'JSON'
{"name":"train_submit","arguments":{"job_id":"agent-demo","model":"configs/model/mini.yaml","dataset":"data/sft/demo.jsonl","lora":true,"dry_run":true}}
JSON
```

确认预览后，将 `dry_run` 改为 `false`，把返回的 `data.plan_hash` 填入 `arguments.plan_hash` 后再次调用。
使用 `job_status` 查询同一 `job_id`。任务成功后，把 `data.model` 传给 `inference_batch`。
下面使用默认任务目录演示批量推理。结果在 `data.results` 中按输入顺序排列，`index` 从 0 开始。

```bash
minillm call --json <<'JSON'
{"name":"inference_batch","arguments":{"model":"outputs/jobs/agent-demo/model","prompt":["什么是 Flink？","什么是 Checkpoint？"],"max_tokens":64}}
JSON
```

宿主应限制可访问的本地文件和计算资源，并按需开放训练提交与取消权限。
工具复用 CLI 的执行权限，预览摘要只用于检查计划一致性。

### 通过 MCP 接入 Agent

在项目虚拟环境中运行 `python -m pip install -e '.[mcp]'`。支持 stdio 的 MCP 客户端可以启动
`minillm-mcp` 或 `python -m minillm.mcp_server`。下面的客户端配置示例只开放模型查询与推理。
请把解释器路径替换为实际绝对路径。

```json
{
  "mcpServers": {
    "minillm": {
      "command": "/path/to/MiniLLM/.venv/bin/python",
      "args": ["-m", "minillm.mcp_server", "--tool", "model_list",
               "--tool", "inference_run", "--tool", "inference_batch"]
    }
  }
}
```

- 每个 `--tool` 开放一个工具，未指定时开放全部工具。训练场景可追加 `train_submit`、
  `distill_submit`、`job_status` 和 `job_cancel`。工具名称和参数与 `minillm tools --json` 一致。
- MCP 客户端通过 `tools/list` 发现工具，通过 `tools/call` 传入上文的 `name` 和 `arguments`。
  读取 `structuredContent` 或文本中的同一份 JSON，调用失败时检查 `isError`。
  后台训练提交后仍需轮询任务状态，停止客户端不会主动取消后台任务。
- 每次调用启动独立 CLI 进程，批量推理可以在一次调用中复用模型。
  相对路径以服务进程的工作目录为准，建议显式传入模型、数据、任务目录和注册表的绝对路径。
  工具列表只限制操作类型，文件访问权限由宿主环境控制。仅连接受信任的本地客户端。

### 常驻推理服务

用本地 MiniLLM、Qwen3 模型目录或已注册的 `@版本名` 启动服务。下例假设注册表已有激活版本。
默认在启动时解析一次别名并固定模型。需要自动部署时可启用下文的 `--follow-active`。

```bash
minillm service start --name chat --model @active --port 8080 --json
minillm service status --name chat --json
minillm service list --json
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/models
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"chat","messages":[{"role":"user","content":"什么是 Flink？"}],"max_tokens":64,"stream":true}'
minillm service stop --name chat --json
```

JSON 和 MCP 工具为 `service_start`、`service_status`、`service_list`、`service_stop`。
省略端口时由系统分配。等待 `data.status` 为 `running` 后，将返回的 `base_url` 作为 OpenAI 兼容客户端的
API 根地址，`name` 作为模型 ID。用 `health_url` 检查 HTTP 响应和忙闲状态。服务只监听
`127.0.0.1`，无身份验证，仅适用于受信任的本机环境。

- `POST /v1/chat/completions` 接受文本消息数组 `messages`，支持 system、user 和 assistant，最后一条须为 user。
  Qwen3 使用原生对话模板，字节模型将多轮历史拼为带角色标记的文本。
  `POST /v1/completions` 接受单个字符串 `prompt`。两者支持 `stream`、`max_tokens`、`temperature`、
  `top_p`、`seed`、`frequency_penalty` 和 `presence_penalty`。流式输出使用 SSE，以 `[DONE]` 结束。
  暂不支持工具调用或多模态内容。
- 流式和普通请求共享连续批处理引擎。服务在生成步骤之间接收新请求，按到达顺序补入空位。
  `service start` 的 `--max-num-seqs` 限制同时运行的序列数（默认 16），
  `--max-num-batched-tokens` 限制每步处理的 token 数（默认 4096），长提示会分块处理。
  实际并发还取决于 KV 缓存容量。慢客户端可能在一个 SSE 事件中收到多个 token。
- `--max-requests` 限制运行和等待的请求总数（默认 64），达到上限时新请求返回 HTTP 503
  和 `server_busy`。可通过 `GET /health` 查询运行数 `running`、等待数 `queued`、
  总上限 `capacity` 和是否有在途请求 `busy`。调整以上配置需重启服务。
- 同名同配置重复启动返回已有服务。启动和停止默认最多等待 30 秒，可用 `--timeout` 调整。
  若仍为 `starting` 或 `stopping`，继续查询状态。停止时等待正在处理的请求结束。
  `failed` 时查看 `error` 和 `outputs/services/<服务名>/worker.log`，进程异常退出时状态为 `interrupted`。
  所有服务命令可通过 `--services-dir` 指定相同的状态根目录。
- 默认使用 CPU。指定 `--device cuda` 或 `cuda:N` 时，服务与相同 `--jobs-dir` 下的训练任务共享 GPU 预约。
  等待设备时保持 `starting`，运行期间独占预约，停止后释放。

### 常驻服务并发压测

先启动本机常驻服务，等待状态变为 running。使用服务名选择目标，端口从服务状态读取。
建议在单独的测试服务上执行，压测请求也会占用服务的队列和 GPU 配额。

```bash
minillm service benchmark --name chat --prompt "你好" --prompt "什么是 Flink？" \
  --concurrency 1 --concurrency 4 --concurrency 8 --requests 100 --warmup 8 \
  --max-tokens 16 --timeout 30 --output outputs/benchmarks/chat.json --json
```

本地 JSON 或 MCP 工具名为 `service_benchmark`。同一组提示词按顺序循环，每档独立预热，预热请求不计入正式统计。
`requests` 是每档的正式请求总数。并发档位不可重复，每档并发数上限取请求数和 128 中的较小值。
每个客户端收到完整响应后再发下一次请求。`timeout` 限制单次网络读写的等待秒数。
报告通过标准输出返回，`output` 可选，指定后另存一份 JSON 文件，不覆盖已有报告，不记录提示词正文。

```json
{"name":"service_benchmark","arguments":{"name":"chat","prompt":["你好","什么是 Flink？"],"concurrency":[1,4,8],"requests":100,"warmup":8,"max_tokens":16}}
```

- 每档的 `requests_per_second` 和 `tokens_per_second` 分别用成功请求数和实际生成的 Token 总数除以整档耗时。
  请求走 `/v1/completions`，逐次新建连接。流式请求可传 `"stream_options":{"include_usage":true}`，
  服务会在 `[DONE]` 前发送 choices 为空数组的 usage 事件。未启用该选项时保持原有格式。
- `latency_ms` 从发起请求计到收到 `[DONE]`。`ttft_ms` 从发起请求计到收到第一个生成事件，
  包含连接和排队时间。首个 Token 可能还未组成完整字符。零输出请求不计入首 Token 统计。
  两项均只统计成功样本，报告样本数、平均值和按最近秩计算的 P50、P95、P99。没有样本时延迟为 null。
- 请先检查 `failed`、`errors`、`warmup_errors`。压测命令完成不保证每个请求成功。
  `same_target_at_end` 仅比较首尾服务进程和版本。比较模型性能时建议固定版本，避免测量期间热切换。

### 自动部署与热更新

将服务和训练工作流指向同一个注册表。注册表需已有激活版本，设备需能同时容纳新旧两套模型和 KV 缓存。
以下命令启动一个跟随激活版本的服务。JSON 和 MCP 调用 `service_start` 时传入
`"model": "@active", "follow_active": true`。

```bash
minillm service start --name chat --model @active --follow-active --registry outputs/registry.sqlite --port 8080 --json
minillm service status --name chat --json
curl http://127.0.0.1:8080/health
```

服务每秒检查一次激活版本。工作流通过评测并激活、手动执行 `model activate` 或
`model rollback` 后，服务在后台校验文件、加载模型并试生成一个 token。切换前再次确认目标仍然有效。
切换时进程和端口保持不变，已接收的请求由原模型完成，新请求交给新模型。

用 `service status` 查看 `data.deployment`。`target` 是本轮检测到的注册表版本，`version` 是接收新请求的版本，也可通过 `/health` 查询。
`status` 从 `loading`（加载中）进入 `draining`（等待原模型完成请求），最后为 `ready`。
Agent 应确认状态为 `ready` 且 `version` 与预期版本一致。
若更新失败，`status` 为 `failed`，`error` 记录原因，原模型继续服务，5 秒后重新检查。
服务不会修改共享注册表。需要全局回退时，可在确认上一个版本可用后执行
`minillm model rollback --registry outputs/registry.sqlite --json`。

### 灰度发布与自动回退

在已有稳定激活版本时启动以下服务。首次启动直接使用当前激活版本，后续注册表变化才会触发灰度。
不传 `--canary-percent` 时保留原来的直接热切换行为。灰度期间需同时容纳两套模型和 KV 缓存。

```bash
minillm service start --name canary-chat --model @active --follow-active \
  --registry outputs/registry.sqlite --canary-percent 10 --canary-samples 20 \
  --canary-max-p95-ms 2000 --json
minillm service status --name canary-chat --json
```

- `--canary-percent` 取 1 到 99，按服务收到的请求顺序累计分流。示例每 10 个请求中第 10 个交给候选模型。
  单次请求包括整个 SSE 流都由同一个版本处理。新旧版本共用 `--max-requests` 总上限。
- 候选模型预热成功后，`data.deployment.status` 变为 `canary`。`version` 表示稳定版，`target` 表示候选版。
  `data.deployment.canary` 和 `GET /health` 的 `canary` 字段提供候选请求数、在途数、成功数、错误数和 P95。
  控制台的推理服务区域也显示灰度进度。响应的 `system_fingerprint` 标明实际版本，压测报告按档位在
  `versions` 中汇总各版本成功请求数。
- `--canary-samples` 默认为 20，最多 10000。达到指定成功样本数后检查 P95，并再次确认注册表目标。
  通过后自动切换全部新请求，旧版处理完在途请求后释放。流量不足时继续等待，不会按时间自动放量。
- 首次候选内部推理错误立即停止分配新流量。可选的 `--canary-max-p95-ms` 在样本收齐后生效，
  统计从进入服务队列到模型生成结束的时长，包含排队，不包含网络传输。参数错误、队列拒绝及取消不计入有效样本。
  发生错误或超过延迟上限时服务回退到稳定版，状态为 `rolled_back`，原因见 `error`。
- 回退仅作用于当前服务，注册表和其他服务保持原状。沿用相同服务名、状态目录、注册表和灰度模式重启时，
  服务会保留稳定版本及已回退的目标。未完成的灰度重新计数。要重试已回退的版本，先让服务观察到注册表切换到
  稳定版，再重新激活候选。全量切换完成后停止该轮监测，后续可用 `model rollback` 发起版本回退。

### 端到端发布回归测试

在仓库根目录运行以下命令。测试使用临时目录和 CPU 训练微型模型，无需下载权重。
它会在本机随机端口启动两个 HTTP 服务。环境禁止回环通信时，测试会显示跳过。

```bash
OMP_NUM_THREADS=1 .venv/bin/python -m unittest tests.test_end_to_end -v
```

测试通过 Agent JSON 接口注册两版问答数据，删除原始文件后用快照训练，并核对数据血缘。
同一问题的答案从 A 改为 B，旧版模型应被新评测门槛拦截。新版通过后，测试用 HTTP 响应中的
`system_fingerprint` 和实际答案核对灰度流量。一个服务完成切换，另一个因候选请求超过
1 毫秒的 P95 上限而单独回退。最后执行 `model rollback`，确认两个服务都回到原版。
样例只验证发布流程，不能衡量模型泛化能力。

### 持续集成与发布检查

[GitHub Actions 工作流](.github/workflows/agent-release.yml) 在提交拉取请求、推送到 `main`、
推送 `v*` 标签或手动触发时，用 Linux、Python 3.11 和 CPU 版 PyTorch 2.6.0 构建并验证 wheel。
检查覆盖训练工作流、DAG 调度与重试、灰度发布、服务管理、压测、推理引擎、管理 API 和端到端发布。
任一必测用例失败或跳过都会导致检查失败。

推送版本标签时，标签必须与安装包版本一致，例如 `0.1.0` 对应 `v0.1.0`。
通过检查后可在该次运行的 Artifacts 中下载 `minillm-wheel`。工作流不会发布到 PyPI 或部署线上服务。

在仓库根目录用全新的 Python 3.11 虚拟环境复现检查，使用空目录存放本次构建的 wheel。

```bash
wheel_dir=$(mktemp -d)
python -m pip wheel --no-deps . --wheel-dir "$wheel_dir"
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
wheel=("$wheel_dir"/minillm-*.whl)
python -m pip install "${wheel[0]}[api]" numpy
python -m pip check
OMP_NUM_THREADS=1 python scripts/check_release.py
```

### 注册数据集并追溯训练版本

用 `dataset register` 将训练文件或数据目录复制到本地，版本名不能覆盖。注册和查询命令使用裸名称，
训练、校验和评测的 `--dataset` 参数使用 `@版本名`。下例从一个问答文件训练模型，再按数据版本查询使用记录。

```bash
minillm dataset register --name qa-v1 --dataset data/sft/demo.jsonl --json
minillm dataset list --json
minillm dataset verify --name qa-v1 --json
minillm dataset validate --dataset @qa-v1 --max-length 256 --json
minillm train submit --job-id qa-run --model configs/model/mini.yaml --dataset @qa-v1 --wait --json
minillm model register --name qa-model-v1 --job-id qa-run --json
minillm dataset lineage --name qa-v1 --json
```

更新源文件后，可指定父版本并查看有变化的文件、行数、内容摘要和来源统计。

```bash
minillm dataset register --name qa-v2 --dataset data/sft/demo.jsonl --parent qa-v1 --json
minillm dataset diff --left qa-v1 --right qa-v2 --json
minillm dataset register --name flink-data-v1 --dataset data/bigdata --json
minillm qwen3 submit --job-id flink-run --model /models/Qwen3-0.6B --dataset @flink-data-v1 --dry-run --json
minillm qwen3 evaluate --model /models/Qwen3-0.6B --dataset @flink-data-v1 --json
```

- 默认根目录为 `outputs/datasets`，可用 `--datasets-dir` 指定。每版独立保存注册记录和完整快照，
  父版本只记录来源关系。单文件 TXT 默认用于预训练，JSONL 默认用于微调或蒸馏，文本 JSONL 请指定
  `--stage pretrain`。注册检查非空、样本字段和审核状态，有 `status` 的记录必须为 `approved`。
  `rows` 包含保留集，TXT 按非空行统计。实际训练样本数见训练预览。
- Qwen3 使用目录版本，评测读取其中的 `sft/test.jsonl`。字节模型也可从目录版本读取单个
  `cpt/train.jsonl` 或 `sft/train.jsonl`。注册目录可包含训练分片，具体文件范围见下文“数据集快照与模型溯源”。
- 任务提交时校验快照并将版本摘要写入 `plan.snapshot`，续训使用任务自己的输入副本。
  `dataset lineage` 按版本摘要查找任务和已注册模型。自定义路径时传入对应的 `--jobs-dir` 和 `--registry`。
  字节模型须通过 `model register --job-id` 保留关联。直接用文件路径提交的旧任务不会自动关联。
- JSON 和 MCP 工具为 `dataset_register`、`dataset_list`、`dataset_verify`、`dataset_diff`、
  `dataset_lineage` 和 `dataset_validate`。

### Agent 自动化训练工作流

一次提交即可排队训练、按任务名注册模型版本、评测并按策略决定是否激活。
[示例配方](configs/workflows/demo.yaml) 默认在 CPU 上微调，只评测候选模型。路径相对于命令启动目录。
在仓库根目录运行以下命令，使用独立的演示注册表。

```bash
minillm workflow submit --recipe configs/workflows/demo.yaml --job-id flow-demo \
  --registry outputs/flow-demo.sqlite --dry-run --json
minillm workflow submit --recipe configs/workflows/demo.yaml --job-id flow-demo \
  --registry outputs/flow-demo.sqlite --wait --json
minillm job status --job-id flow-demo --json
```

Agent 可通过 JSON 或 MCP 调用 `workflow_submit`，先传 `dry_run: true` 查看计划，
再用 `plan_hash` 携带预览摘要正式提交。摘要包含训练输入、注册表、题集内容摘要、评测参数和基线版本。
默认后台执行。用 `job_status` 轮询，训练阶段仍支持 `job_pause`、`job_resume` 和 `job_cancel`。

```json
{"name":"workflow_submit","arguments":{"job_id":"flow-demo","recipe":"configs/workflows/demo.yaml","registry":"outputs/flow-demo.sqlite","dry_run":true}}
```

配方中的 `training.name` 支持 `train_submit`、`distill_submit`、`qwen3_submit`。
`training.arguments` 使用相应工具的参数，由工作流统一指定任务名、任务目录、注册表、等待方式与计划校验参数。
`suite` 指向评测 YAML，`max_tokens` 默认为 64。提交时复制题集，暂停后恢复使用原快照。

| mode | 评测和发布行为 |
| --- | --- |
| evaluate（默认） | 评测新版本，保留当前激活版本。首次训练可用 |
| compare | 与计划中固定的已激活版本对比，返回门槛判断，保留当前激活版本 |
| promote | 与固定基线对比，报告写入成功且全部达标后尝试激活。若当前基线已变，拒绝切换 |

- `data.status` 表示训练状态。训练成功后继续检查 `data.workflow.status`。
  registering、evaluating、activating 表示后续步骤仍在进行，succeeded 表示流程完成。
  只有 `data.workflow.activated` 给出版本名时才表示本次已激活。启用 `--follow-active` 的服务会跟随激活版本，其他服务需重启。
- rejected 表示未通过门槛。failed 表示某个步骤出错，可查看 failed_stage 和 error。
  interrupted 表示后续步骤中断，请检查注册表和报告。训练产物与已注册的候选版本会保留。
  评测报告位于任务目录的 `evaluation.json`。重复提交相同计划返回已有状态，不重复训练或发布。
- 只向受信任且有注册及发布权限的本地客户端开放 `workflow_submit` 和工作流续训权限。
  远程 API 仅允许 operator 提交服务端配置的配方，详见[远程指南](docs/remote.md)。

### Agent 自动调参与实验排名

[搜索配方](configs/workflows/search.yaml) 在 CPU 上组合两种学习率和两个训练轮数，共训练 4 个候选模型。
以下示例用独立注册表，默认只评测。运行前应将演示数据和题集替换为适合任务的训练集与独立验证集。

```bash
minillm experiment submit --experiment-id search --recipe configs/workflows/search.yaml --registry outputs/search.sqlite --dry-run --json
minillm experiment submit --experiment-id search --recipe configs/workflows/search.yaml --registry outputs/search.sqlite --json
minillm experiment status --experiment-id search --json
```

Agent 可通过 JSON 或 MCP 调用 `experiment_submit`，预览时传 `dry_run: true`，正式提交时传入
预览返回的 `plan_hash` 并移除 `dry_run`。默认后台执行，传 `--wait` 可前台运行。
用 `experiment_status` 轮询同一 `experiment_id`，用 `job_status` 查看 `current` 对应的训练任务。
同名同计划重复提交返回已有状态。实验记录位于任务根目录的 `.experiments/<实验名>/status.json`。

- Qwen3 使用 `qwen3_submit`，网格支持 `lr`、`epochs`、`batch_size` 和 LoRA `rank`。
  搜索只读取训练与验证数据，跳过内置的 sft/test.jsonl 评测。独立提交 Qwen3 训练仍保留原有测试集评测。
- 使用 `train_submit` 或 `distill_submit`。在工作流配方中添加 `grid`，可搜索 `lr`、`epochs`、
  `batch_size`、`seed` 和微调的 `lora`。网格值覆盖同名训练参数。按参数名排序后依列表顺序组合，
  每次最多 32 组，依次进入本地队列。各任务名从 `search-001` 开始，独立注册模型并保存评测报告。
- `metric` 默认按 `domain_pass` 降序排名，也支持 `domain_exact`、`keypoint_recall`、`general_exact`
  降序或 `risk_rate` 升序。同分时优先选择先执行的组合。`results` 包含每组参数、分数和报告路径。
- `evaluate` 对所有成功评测的版本排名。`compare` 和 `promote` 只对通过同一基线门槛的版本排名。
  `ranking` 列出入选版本，`best` 是第一名。仅 `promote` 会在全部评测完成且基线未变时激活第一名，
  可配合 `--follow-active` 自动部署。全部未达标时返回 `rejected`。训练、评测失败或中途暂停会终止实验，
  已完成的报告会保留。仅向受信任且有训练、注册和发布权限的客户端开放提交工具。

### 按目标和预算自主训练

Agent 指定目标分数、训练预算和允许搜索的配方。下面使用已有的 [CPU 搜索配方](configs/workflows/search.yaml)，
在 4 组候选中最多尝试 3 组。示例数据仅用于检查流程，0.85 是停止条件，不能保证达到。

```bash
minillm goal submit --goal-id flink-demo --recipe configs/workflows/search.yaml \
  --target-score 0.85 --max-experiments 3 --patience 2 --max-train-seconds 120 \
  --registry outputs/goal-demo.sqlite --dry-run --json
```

如需训练 Qwen3，可安装 qwen3 可选依赖，将 [Qwen3 目标配方](configs/workflows/qwen3-goal.yaml) 中的
`model` 替换为本地基座目录，检查训练数据和题集后改用该配方。它搜索学习率、LoRA rank 和批大小，
并在搜索后单独复核 Flink 保留集。设备为 auto，无 GPU 时会使用 CPU，建议同时设置训练秒数上限。

确认预览后，把 `--dry-run` 换成 `--plan-hash <返回的摘要>` 提交。可增加 `--wait` 前台运行。
同名同计划提交返回已有记录。JSON 和 MCP 使用 `goal_submit`、`goal_status`、`goal_report`、
`goal_pause`、`goal_resume`。远程请求使用[服务端配方别名](docs/remote.md#远程编排与目标训练)。

```bash
minillm task list --kind goal --json
minillm goal status --goal-id flink-demo --json
minillm task events --kind goal --task-id flink-demo --offset 0 --timeout 20 --json
minillm goal report --goal-id flink-demo --json
```

- 目标沿用实验配方。默认 `--strategy auto` 先跑第一组，再选择与当前最优组合在各参数排序中距离之和最小的候选。
  距离相同时参考各参数值已观测的平均分。优先选择通过门槛的模型作为参照。`--strategy grid` 按原始顺序执行。
  `--reuse-goal <已结束的目标名>` 在输入摘要、基线和指标相同且原推荐参数仍在网格内时，优先重试它。
  不沿用旧分数。每次只运行一个候选，便于根据结果调整下一次选择。
- `evaluate` 模式只看验证题集的主指标。`compare` 要求已有激活基线，只有通过配方题集门槛的候选可以推荐。
  `risk_rate` 达到或低于目标即停止，其他指标达到或超过目标即停止。`promote` 不能用于目标训练。
  目标不切换激活版本，正式发布应由有权限的操作者另行审核。
- 可在配方顶层添加 `holdout: path/to/final.yaml`。预览检查其摘要、格式以及与验证集的同文问题重复。
  搜索结束后只对最佳候选做一次保留集复核，结果不会反馈给搜索。`compare` 复核未通过会撤回推荐。
  训练集去重、语义重合和跨目标重复使用保留集仍需数据负责人检查。
- `--max-experiments` 默认 10，候选总数最多 32。`--patience N` 在连续 N 次未改善时停止。
  可同时设置 `--max-train-seconds 1800`、`--max-gpu-hours 8`、`--gpu-hour-price 3 --max-cost 24`。
  费用按用户提供的单卡小时价格估算，币种由用户决定。按实际预约卡数乘训练用时累计，CPU 不消耗卡时。
  从资源分配后到训练导出结束计时，包含训练内验证，排队、外部题集评测和复核不计。
  到期后在下一次取消检查停止，可能有单步超时，不提供硬实时限额。预算按目标独立累计。
- `goal pause` 在候选之间暂停，`goal resume` 保留已有结果和用量。请勿直接暂停目标的子任务。
  协调进程中断后可恢复已完成的候选。如果训练本身中断且没有可信的完整用量，目标会失败，需核对用量后另建目标。
- 状态文件位于 `<jobs-dir>/.goals/<goal-id>/status.json`。`succeeded` 表示验证目标达成，
  `exhausted` 表示用尽候选、次数、耐心或预算，仍可能有可供参考的最佳版本。`stop_reason` 说明停止原因。
  每个结果包含评测报告路径、参数、分数、用量和最近 1000 步内的损失变化。验证损失回升同时训练损失降低时，
  `possible_overfit` 提示可能过拟合。`recommendation` 为注册版本引用，无可推荐版本时为 null。
- `task list` 汇总同一任务根目录中的 job、dag、experiment 和 goal。`task events` 每次读取最多 100 条状态事件。
  后续请求使用返回的 `next_offset`，`timeout` 可设 0 到 30 秒等待新事件。原始训练指标仍由 `job metrics` 提供。

### DAG 工作流编排

[示例 DAG](configs/workflows/dag.yaml) 并行启动 baseline 和 candidate，两者都成功后，
followup 读取 candidate 注册的模型继续微调。candidate 失败且重试耗尽或被取消时改走 fallback。
示例只做训练和评测，使用独立注册表。所有路径相对于命令启动目录。

```bash
minillm dag submit --dag-id demo --recipe configs/workflows/dag.yaml --registry outputs/dag.sqlite --dry-run --json
minillm dag submit --dag-id demo --recipe configs/workflows/dag.yaml --registry outputs/dag.sqlite --json
minillm dag status --dag-id demo --json
```

本地 JSON 和 MCP 工具为 `dag_submit`、`dag_status`、`dag_resume`。
先传 `dry_run: true` 检查依赖和训练计划，提交时移除该字段并传入返回的 `plan_hash`。
默认后台运行，提交和恢复时均可传 `--wait`。仅向可信且具有相应工作流发布权限的客户端开放。
远程管理 API 通过 [dags 别名](docs/remote.md#远程编排与目标训练) 开放提交。

- `nodes` 以节点名为键。每个 `recipe` 指向一个工作流 YAML，`needs` 列出直接依赖。
  缺失依赖和循环依赖会在执行前报错。顶层 `max_parallel` 默认 2，排队中的节点也占用并发名额。
  各节点仍由本地训练队列分配设备。
- `priority` 为 0 到 100 的整数，默认 0。同一 DAG 内满足依赖和重试时间的节点按数值从高到低提交，
  同优先级沿用拓扑顺序。优先级不会抢占运行中的任务，也不会改变设备队列中已有任务的顺序。
- `when` 在所有直接依赖结束后判断。`success`（默认）要求全部成功，`failure` 要求至少一个失败或取消，
  `rejected` 要求至少一个未通过评测门槛，`always` 无条件执行。条件不满足的节点标为 skipped。
  即使补救分支成功，整体状态仍保留上游失败、取消或未达标的结果。
- `model_from` 可在 success 分支中指定一个直接依赖，供下游 train_submit 加载该节点成功注册的
  MiniLLM 模型。下游配方仍需提供可预览的模型配置，架构、上下文长度及其他训练和评测输入须匹配。
  运行时再绑定实际权重，并把完整计划摘要记入该次尝试。
- `retries` 默认 0，最多额外重试 3 次。执行失败后以新任务名从头重试，取消和评测拒绝不会触发重试。
  使用 `data.nodes.<节点名>.history` 查看各次任务、报告和错误。任务名为 `<编排名>.<节点名>.<尝试序号>`。
- 启用重试后，可设置 `retry_delay_seconds` 为 0 到 3600 的整数，默认 0 表示立即重试。
  例如，给 candidate 配置 `priority: 80`、`retries: 3` 和 `retry_delay_seconds: 10`，
  连续失败后会依次等待 10、20、40 秒再参与调度。等待期间节点保持 `pending`，不占用并发名额。
  `dag status` 返回的 `data.nodes.candidate.retry_at` 是最早可重试的 Unix 时间戳（秒），
  控制台按本地时间显示。恢复 DAG 时沿用已保存的时间，过期后即可参与调度。
- 用 `job pause` 暂停正在训练的节点。编排器检测到暂停后停止启动新节点，等待其他在途节点结束。
  整体状态变为 paused 或 interrupted 后运行 `minillm dag resume --dag-id demo --json`。
  恢复时保留已完成的节点，接管仍在运行的任务，并对可恢复的中断训练使用原检查点。
  配方快照、进度和后台日志位于任务根目录的 `.dags/<编排名>/`，未启动节点仍须能读取原始训练输入和题集。

### 从训练计划到推理

下面复用示例训练文件。预训练只接受单个 TXT 或含 text 的 JSONL。微调和蒸馏读取单个
prompt/response JSONL 文件。有 status 的行必须为 approved。请只指定训练集，命令不检查与评测题的语义重合。
`samples` 为训练样本数，长预训练文本可能被切成多个样本。

```bash
minillm train submit --job-id demo-base --stage pretrain --model configs/model/mini.yaml \
  --dataset data/pretrain/demo.txt --epochs 50 --wait --json

minillm train submit --job-id demo-chat --model outputs/jobs/demo-base/model \
  --dataset data/sft/demo.jsonl --epochs 150 --lora --lr 0.01 --dry-run --json

minillm train submit --job-id demo-chat --model outputs/jobs/demo-base/model \
  --dataset data/sft/demo.jsonl --epochs 150 --lora --lr 0.01 --wait --json

minillm job list --json
minillm job status --job-id demo-chat --json
minillm model list --json
minillm inference run --model outputs/jobs/demo-chat/model --prompt '请解释 Flink Checkpoint 的工作原理' --max-tokens 128 --json

minillm distill submit --job-id demo-student --teacher outputs/jobs/demo-chat/model \
  --model configs/model/mini.yaml --dataset data/sft/demo.jsonl --epochs 5 --wait --json
```

- `--dry-run` 校验格式、长度和输入摘要，不加载权重、不写任务。执行时可追加 `--plan-hash` 和预览返回的
  `data.plan_hash`，以拒绝已改变的计划。摘要涵盖输入内容、训练参数及任务目录，不包含代码和依赖版本。
- 默认后台提交，使用 `job status` 轮询。可能清理子进程的容器或沙箱应使用 `--wait` 前台执行。
  相同任务名和计划再次提交只返回原状态，不会重复执行或等待。改变计划或从头重试请换新任务名。有检查点时可用 `job resume` 续训。
- 训练开始后，`data.progress` 约每秒更新一次，包含当前轮次 `epoch`、轮内批次 `step`、
  每轮批次数 `steps_per_epoch` 和本轮截至当前的平均损失 `mean_loss`。
  用 `minillm job cancel --job-id demo-chat --json` 请求取消。`cancel_requested` 表示请求已记录，
  工作进程会在批次间和发布模型前检查请求。继续轮询至终态，`cancelled` 表示已取消且未发布模型。
  重复取消已结束的任务会返回原状态。
- `success` 表示命令调用成功，训练结果看 `data.status`。仅在 `succeeded` 后读取 `data.model`。
  `queued`、`running` 表示尚未完成，`paused` 表示已保存并暂停，`failed` 可查看 error，`interrupted` 表示工作进程已退出且没有终态。
  命令错误返回 `{"success":false,"error":{"type":"...","message":"..."}}`，输入错误退出码 2，其他异常退出码 1。
- 通过 `--jobs-dir` 选择任务根目录，默认 `outputs/jobs`。每个任务保存输入副本、status.json 和成功导出的 model，
  后台任务另有 worker.log。模型权重和训练文件均占用额外磁盘空间。只使用受信任的本地目录。
- 训练默认使用 CPU，可选单张或多张 CUDA GPU，支持 llama 和 legacy 字节模型。YAML 从头初始化，权重目录加载已有参数并重建优化器。
  LoRA 在保存前合并。蒸馏只计算回答和结束符，以相同权重混合标签交叉熵与教师到学生的 KL 散度，温度为 1。
  单条样本的训练仅验证流程。Qwen3 本地推理需安装 qwen3 可选依赖。
  Qwen3 LoRA 训练使用下文的 `qwen3 submit`，与字节模型共用任务管理命令。

### 训练指标、日志和异常诊断

对 MiniLLM 预训练、微调、蒸馏及 Qwen3 任务，可通过以下命令查看进度和导出损失曲线。

```bash
minillm job status --job-id demo-chat --json
minillm job metrics --job-id demo-chat --limit 500 --output outputs/reports/demo-chat.svg --json
minillm job logs --job-id demo-chat --source events --json
minillm job logs --job-id demo-chat --source metrics --offset 0 --limit 20 --json
minillm job diagnose --job-id demo-chat --json
```

- `job_metrics` 返回最近的 `history` 和最新指标 `latest`，默认 100 条，最多 10000 条。
  可选的 `output` 必须是新 SVG 文件，横轴为全局更新步数，纵轴为单步训练损失 `loss`。
  `mean_loss` 为本轮累计平均值，`lr` 为当前学习率。Qwen3 在验证步额外记录 `validation_loss`。
  不同训练阶段的损失含义可能不同，请结合 `stage` 解读。
- `job_status` 的 `progress` 包含 `global_step`、`total_steps`、每秒更新步数 `steps_per_second`、
  每秒样本数 `samples_per_second` 和预计剩余训练秒数 `eta_seconds`。估算基于本次执行最近最多 20 个
  步间隔，刚启动或恢复的第一步速度为空，最终导出和训练后评测耗时不在估算内。
- `job_logs` 默认读取最近 50 行。可选 `events`（任务状态变化）、`metrics`（每步 JSON）或
  `worker`（后台进程输出）。从头读取时传 `offset=0`，后续轮询将 `next_offset` 作为下一次的字节偏移。
  单次最多 1000 行，超长行按 64 KiB 分段。续训会将指标回退到检查点，`attempt` 变化后请重新读取指标，
  状态事件日志会保留历次执行记录。
- `job_diagnose` 返回等待原因或任务错误。暂停、失败、中断时会校验计划、输入副本和检查点，
  Qwen3 还会检查原模型文件。大模型和大数据集计算摘要需要时间。诊断只读，不会自动恢复任务。
- 新任务在目录中追加 `events.jsonl` 和 `metrics.jsonl`，多进程训练只由主进程写指标。
  历史任务没有记录的步骤不会补写。监控文件写入失败时可查看 `monitor_error`。

### 通过 Agent 训练和评测 Qwen3

安装 `python -m pip install -e '.[qwen3]'`，将下例的模型路径替换为本机的 Qwen3 基座目录。
默认使用 [Qwen3 配置](configs/training/qwen3.yaml)。任务读取配置里的训练参数，输出统一写入任务目录。
可用 `--model`、`--dataset`、`--device` 覆盖配置。模型也可以是本地 LoRA 目录或已注册的 `@版本名`。

```bash
minillm qwen3 submit --job-id qwen-demo --model /models/Qwen3-0.6B \
  --dataset data/bigdata --stage sft --pause-after 1 --dry-run --json
minillm qwen3 submit --job-id qwen-demo --model /models/Qwen3-0.6B \
  --dataset data/bigdata --stage sft --pause-after 1 --wait --json
minillm job resume --job-id qwen-demo --wait --json
minillm model register --job-id qwen-demo --name qwen-demo-v1 --json
minillm qwen3 evaluate --model @qwen-demo-v1 --dataset data/bigdata/sft/test.jsonl --json
```

- JSON 和 MCP 工具为 `qwen3_submit`、`job_status`、`job_pause`、`job_resume`、`job_cancel`、
  `model_register` 和 `qwen3_evaluate`。提交时可传入预览返回的 `plan_hash`。省略 `--wait` 即后台训练。
- `--stage` 可选 `cpt`、`sft`、`cpt-sft`、`sft-dpo` 或 `cpt-sft-dpo`。每个阶段读取
  `<阶段>/train.jsonl` 或 `<阶段>/train/**/*.jsonl`，所有任务都需要 `sft/validation.jsonl` 和
  `sft/test.jsonl`。任务复制所需数据，启动和续训时校验模型文件摘要。请保留本地基座和输入适配器。
- 使用 `--world-size 2` 启动单机双进程训练。配置中的 `training.save_steps` 控制检查点间隔。
  `job resume` 只恢复任务目录内的检查点。已有脚本生成的 `latest.pt` 和带历史回放的增量训练仍使用原脚本。
- 成功后 `model/` 保存最终适配器，`model/best/` 保存验证损失最低的适配器。
  `model/metrics.json` 包含训练前后的验证和测试结果。单独运行 `qwen3 evaluate` 返回回答损失、
  精确匹配率和逐题回答。需要按 YAML 题集对比或激活版本时使用 `evaluation compare` 或 `evaluation promote`。

### 暂停与断点续训

MiniLLM 的预训练、微调、LoRA 和蒸馏都支持检查点，包括单机 DDP。下面在第 3 次参数更新后暂停，
再从原任务继续到第 8 轮。示例数据只有一个样本，每轮更新一次。

```bash
minillm train submit --job-id demo-resume --model configs/model/mini.yaml \
  --dataset data/sft/demo.jsonl --lora --epochs 8 --save-every 2 --pause-after 3 --wait --json
minillm job status --job-id demo-resume --json
minillm job resume --job-id demo-resume --wait --json
```

- `--save-every` 默认每 100 个全局更新步保存一次，`--pause-after` 指定从训练开始计算的一次性暂停步数。
  MCP 中的参数分别为 `save_every` 和 `pause_after`。计划预览包含这些设置。
- 运行中可执行 `minillm job pause --job-id 任务名 --json`。收到 `pause_requested` 后轮询状态，
  工作进程在下一次更新后保存并退出。排队任务要等分配到设备并完成一次更新。若请求到达时最后一步已经结束，
  任务可能直接完成。`paused` 时可以恢复，`job cancel` 则终止任务，取消后不能恢复。
- `job resume` 接受 `paused`、`interrupted`、`failed` 且有完整检查点的任务。默认后台续训，
  加 `--wait` 前台执行。MCP 工具为 `job_pause`、`job_status` 和 `job_resume`。
  请使用原 `--jobs-dir` 与任务名。无需重新提供模型和数据，恢复会重新校验计划、输入快照和检查点摘要。
- `data.checkpoint.global_step` 表示最近保存的全局步数。意外中断后，未保存的更新会重新计算。
  第一次保存前中断的任务需要用新任务名重新提交。`data.resume_count` 记录恢复次数。
- 任务目录中的 `checkpoint-步数.pt` 包含模型参数、优化器、轮内进度、累计损失及各进程的随机数状态。
  LoRA 在检查点中保留未合并参数，最终成功后才合并导出。新检查点写入并更新状态后删除前一个检查点，
  请为保存期间的两份文件预留空间。恢复沿用原进程数和设备策略，需要相同的设备类型。
  建议保持代码、依赖和硬件环境一致，GPU 运算可能存在数值差异。

### 训练队列与并发上限

同一 `--jobs-dir` 下的 `train submit`、`distill submit`、`qwen3 submit` 和 `job resume`
共用一个本地队列。下面将并发上限设为 1，提交两个后台任务，并在第二个任务仍排队时调整优先级。

```bash
minillm queue configure --max-running 1 --json
minillm train submit --job-id queue-base --stage pretrain --model configs/model/mini.yaml \
  --dataset data/pretrain/demo.txt --epochs 100 --device auto --json
minillm train submit --job-id queue-chat --model configs/model/mini.yaml \
  --dataset data/sft/demo.jsonl --priority 5 --device auto --json
minillm queue list --json
minillm queue priority --job-id queue-chat --priority 10 --json
minillm queue configure --max-running 0 --json
```

- `max_running` 按任务计数，单个 DDP 任务占一个名额。默认 0 表示不限并发。设置持久保存在任务根目录，
  下调上限不会终止运行中的任务。后台任务各有等待进程，排队时也会占用部分主机内存。
- `priority` 默认为 0，可用负整数。数值越大越优先，同级按输入复制完成后的入队顺序排列。
  初始优先级参与计划摘要。`queue priority` 仅调整本次等待，不改变原计划。恢复任务按初始优先级重新入队。
- `queue list` 返回 `running` 和 `queued`。等待任务的 `position` 从 1 开始，`reason` 为
  `ready`（可启动）、`concurrency_limit`（并发已满）、`devices_busy`（可用 GPU 不足）或
  `cancelling`（取消中）。调度器按顺序选择能满足资源要求的任务。等待多卡的任务不会占住部分设备，
  其他可运行任务可以先启动。持续有更高优先级任务或设备不足时，等待时间可能延长。
- 用 `job cancel` 取消排队任务。工作进程异常退出后，其他进程会在下一次检查队列时回收名额。
  `--wait` 前台执行也遵守队列规则。JSON 和 MCP 工具为 `queue_list`、`queue_configure`、`queue_priority`。

### 单机训练设备调度

先运行 `minillm resource list --json` 查看 CPU 逻辑线程数、PyTorch 可见的 GPU 编号、名称、
总显存字节数和 MiniLLM 预约状态。MCP 客户端可调用 `resource_list`。使用 GPU 需要安装支持 CUDA
的 PyTorch，并确保工作进程可见目标设备。

```bash
minillm resource list --json
minillm train submit --job-id demo-auto --model configs/model/mini.yaml \
  --dataset data/sft/demo.jsonl --device auto --dry-run --json
minillm train submit --job-id demo-auto --model configs/model/mini.yaml \
  --dataset data/sft/demo.jsonl --device auto --json
minillm job status --job-id demo-auto --json
```

`train submit`、`distill submit` 和 `qwen3 submit` 都接受 `--device`。MCP 参数名为 `device`。默认单进程时按下表分配。

| 选项 | 分配规则 |
| --- | --- |
| `cpu` | 使用 CPU，仍受队列并发上限约束 |
| `auto` | 选第一张未预约的可见 GPU，全部忙时排队，没有可见 GPU 时使用 CPU |
| `cuda` | 选第一张未预约的可见 GPU，全部忙时排队，没有可见 GPU 则报错 |
| `cuda:0` 等 | 等待指定 GPU，编号以当前进程的可见顺序为准，无效编号报错 |

- `data.plan.device` 记录请求策略，预览不会预约 GPU。计划摘要绑定策略，自动选卡的实际设备在运行时确定。
  等待时状态为 `queued`，可用 `job cancel` 取消。分配后查看 `data.allocation.device`。
  蒸馏时教师与学生共用一张卡，导出的权重可在 CPU 加载。
- 同一台机器上，请让所有训练和资源查询命令共用同一个 `--jobs-dir`（默认 `outputs/jobs`）。
  工作进程通过该目录下的 `.devices` 文件锁独占 GPU，进程退出后自动释放。优先按 GPU UUID 加锁，
  缺少 UUID 时按可见设备映射标识加锁，此时请保持各进程的设备编号方式一致。
- `reserved` 反映同一任务目录内的训练任务和常驻推理服务预约。常驻服务不占训练并发名额。
  其他程序、单次推理和评测不参与此调度。
  总显存不代表剩余显存，显存不足仍可能导致训练失败。

### 单机多进程训练与蒸馏

`--world-size` 默认为 1。设为 2 或更大时，预训练、全量微调、LoRA 和蒸馏使用 PyTorch DDP。
CLI 会启动并管理子进程，无需额外执行 `torchrun`。MCP 的 `train_submit` 和 `distill_submit`
使用整数参数 `world_size`。

```bash
# 双进程 CPU 验证，使用 Gloo
minillm train submit --job-id demo-ddp-cpu --model configs/model/mini.yaml \
  --stage pretrain --dataset data/pretrain/demo.txt --device cpu --world-size 2 --wait --json

# 两张可见 GPU，使用 NCCL
minillm train submit --job-id demo-ddp-gpu --model configs/model/mini.yaml \
  --dataset data/sft/demo.jsonl --lora --device cuda --world-size 2 --batch-size 1 --json
minillm job status --job-id demo-ddp-gpu --json
```

- 多卡任务使用 `--device cuda`。可用 `CUDA_VISIBLE_DEVICES` 限定候选 GPU，`cuda:N` 只支持单进程。
  可见卡数不足会报错，卡数足够但有其他任务占用时，会释放本轮拿到的卡并排队重试。
  `auto` 在没有可见 GPU 时使用 CPU，有可见 GPU 时按 `cuda` 规则分配。
- `--batch-size` 是每个进程的批大小。每次更新最多处理 `batch_size × world_size` 个样本，
  按参与损失计算的 token 数加权同步梯度。末批保留剩余样本，空分片贡献零梯度。
  每个进程保存完整的模型副本，蒸馏还需容纳教师模型。示例微调数据仅一条，适合验证流程。
- `data.allocation.backend` 和 `data.allocation.devices` 表示通信后端与各进程的设备。
  `data.progress.step` 统计当前轮次的全局更新次数。只有进程 0 写入进度和临时权重，
  全部进程成功退出后才发布模型。使用 `job cancel` 取消整个任务，任一进程失败会终止其余进程。
  Gloo 和 NCCL 需要本机进程间通信权限。

### 统一模型注册表

MiniLLM 字节模型与完整的 Qwen3 LoRA 训练产物共用 SQLite 注册表，默认路径为
`outputs/registry.sqlite`。示例接续上面的训练任务，使用单独的注册表以保留现有部署状态。

```bash
db=outputs/demo-registry.sqlite
minillm model register --registry "$db" --name chat-v1 --job-id demo-chat --json
minillm model register --registry "$db" --name student-v1 --job-id demo-student --json
minillm model activate --registry "$db" --name chat-v1 --json
minillm model alias --registry "$db" --alias candidate --name student-v1 --json
minillm inference run --registry "$db" --model @candidate --prompt '什么是 Checkpoint？' --json
minillm model activate --registry "$db" --name candidate --json
minillm model list --registry "$db" --json
minillm model rollback --registry "$db" --json
```

- 注册时在 `--job-id` 和 `--model 目录` 中二选一。前者要求任务已成功，记录任务名、阶段、计划摘要和损失。
  后者可直接注册导出的 MiniLLM 模型或带有评测报告的 Qwen3 LoRA 目录。注册只保存路径和元数据，
  请保留原文件。MiniLLM 注册时会试加载权重，后续通过注册表加载时校验配置和权重摘要。
- 版本名和模型目录均唯一。别名只能指向固定版本，可再次执行 `model alias` 更改指向。
  使用 `@版本名`、`@别名` 或 `@active` 推理。字节模型训练和蒸馏的 `--model`、`--teacher` 也接受这些引用。
  执行前可用 `--plan-hash` 确认训练输入与预览一致。
- 每个注册表只有一个当前版本，所有模型共用激活历史。激活会固定当时的版本，之后修改别名不会改变部署。
  回滚前会校验上一个版本，失败时保留当前版本。Qwen3 专用脚本需要兼容的 Qwen3 版本，
  混用时建议显式指定版本名。需要独立部署历史时可用 `--registry` 分开存储。
- MCP 工具名为 `model_list`、`model_register`、`model_alias`、`model_activate`、`model_rollback`。
  配置了工具白名单的客户端需按需开放写操作。

### 模型评测、对比与达标激活

下面接续注册表示例，假设 `@active` 是 `chat-v1`，`@candidate` 指向 `student-v1`。
在仓库根目录运行，或用 `--suite` 传入 YAML 题集的绝对路径。

```bash
db=outputs/demo-registry.sqlite
minillm evaluation run --registry "$db" --model @candidate --max-tokens 64 --json
minillm evaluation compare --registry "$db" --model @candidate --baseline @active \
  --output outputs/reports/compare-student-v1.json --json
minillm evaluation promote --registry "$db" --model @candidate \
  --output outputs/reports/promote-student-v1.json --json
```

| CLI | MCP 工具 | 结果 |
| --- | --- | --- |
| `evaluation run` | `evaluation_run` | 返回 `data.candidate.scores`、逐题结果和待复核的 API |
| `evaluation compare` | `evaluation_compare` | 增加基线、分数变化、退化题号和各项门槛判断，默认基线为 `@active` |
| `evaluation promote` | `evaluation_promote` | 重新评测注册候选与 `@active`，写入报告，全部达标后激活 |

- 前两项接受本地目录或注册引用。两种模型均通过本地推理引擎批量贪心生成，默认每题最多 64 个 token。
  评测报告包含题集路径、SHA-256 摘要、门槛、模型路径和逐题答案。`--output` 必须指向新文件，激活时必填。
- 默认题集为 `configs/evaluation/flink.yaml`，检查领域通过率、关键点召回率、风险率和通用题准确率降幅。
  示例门槛仅用于演示，正式部署前请用独立题集校准。单模型评测没有对照组，只返回分数和明细。
- `success` 表示命令执行成功，质量判断看 `data.gate.passed`。未达标时仍返回报告，`promote` 的
  `data.activated` 为 `null`。达标后，注册表在同一事务内重新校验基线和候选的路径及注册文件摘要，
  任一校验失败都会拒绝切换。报告在切换前写入，实际激活版本以命令返回的 `data.activated` 为准。
- 只需评测的 MCP 客户端可仅开放 `evaluation_run` 和 `evaluation_compare`。
  `evaluation_promote` 允许调用方指定题集和门槛，建议仅对有部署权限的可信客户端开放。

## 统一接口

```python
from minillm import AutoModel, Trainer, LLM

model = AutoModel.from_config("configs/model/mini.yaml")
trainer = Trainer(model)
trainer.pretrain("data/pretrain")
trainer.sft("data/sft", use_lora=True)
trainer.save("outputs/my-model")
llm = LLM("outputs/my-model")
print(llm.generate("请解释 Flink Checkpoint 的工作原理"))
```

训练方法接受文件或目录，默认训练一轮，返回最后一轮的平均损失。
预训练读取 UTF-8 TXT 或含 `text` 字段的 JSONL。
微调读取含 `prompt` 和 `response` 字段的 JSONL，仅对回答和结束符计算损失。
LoRA 在微调结束后自动合并。保存目录包含模型配置与推理权重，不含优化器状态。

样例脚本对单条文本预训练 50 轮，对单条问答微调 150 轮，用于演示记忆训练样本。
默认一轮通常会产生乱码。模型按 UTF-8 字节编码，默认上下文为 256 个 token，
含控制符。生成采用贪心解码，默认最多生成 128 个字节。

## 检索与评估

运行训练示例后执行 `OMP_NUM_THREADS=1 python examples/evaluate.py`。

```python
from minillm import Evaluator, RAG

evaluator = Evaluator("outputs/my-model")
rag = RAG(evaluator.llm)
rag.add_documents("data/documents")
rag.build_index()
print(rag.retrieve("Flink Checkpoint", top_k=1))
print(rag.query("Flink Checkpoint", extractive=True))
print(rag.query("Flink Checkpoint", max_new_tokens=64))
print(evaluator.benchmark("你好"))
```

- 索引保存在内存中，支持 UTF-8 TXT 和 Markdown。分块按字符计数，默认长度 160、重叠 16。
  检索结合 TF-IDF 余弦相似度和 BM25，完整短语优先。添加文件后重新构建索引。
- 默认 query 将资料和问题拼入上下文，按字节截取资料，为输出预留空间。
  sources 列出提供给模型的片段。样例模型没有接受带资料的问答训练，生成可能乱码。
  extractive=True 直接返回排名第一的原文片段，跳过模型生成。
- loss 和 perplexity 接收预训练格式的验证集，按预测 token 计权，包含 EOS。
  accuracy 接收 SFT 格式的测试集，计算去掉首尾空白后的完全匹配率。
  recall_at_k 接收检索器与一组（问题，相关路径列表），按问题平均文档召回率。
  示例复用训练集，仅用于检查流程。评测泛化能力时请使用独立数据。
- benchmark 报告单次请求的吞吐量、首 token 延迟、后续平均 token 间隔和模型参数字节数。
  计时按字节 token 计算，不计 EOS。参数大小不包含运行时缓存和激活。

## 训练与生成选项

预训练和微调都支持 batch_size，默认 1。LoRA 可设置 rank 和 alpha，缩放系数为 alpha/rank。
推理默认启用逐层 KV 缓存，可传 use_cache=False 关闭。temperature=0 使用贪心解码，
正温度可配合 top_k 和 top_p 采样。stream 与 generate 共享参数。

```python
for text in llm.stream("你好", temperature=0.8, top_k=20, top_p=0.9):
    print(text, end="", flush=True)
```

## 自研 Transformer 与数值对齐

`configs/model/mini.yaml` 默认使用两层 LLaMA 风格解码器。每层包含前置 RMSNorm、
RoPE、因果注意力、SwiGLU 和残差连接。4 个查询头共享 2 个 KV 头。
将 `num_kv_heads` 设为 1 可使用 MQA，设为 `num_heads` 可使用 MHA。
训练和推理共用注意力实现，缓存保留旋转后的键和原始值。
`LLM` 加载缺少 architecture 字段的旧检查点时走 legacy 路径。

安装可选依赖后，运行包含数值对齐的完整测试。未安装 Transformers 时，对齐测试会跳过。

```bash
python -m pip install -e '.[alignment]'
OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
```

测试在 CPU FP32 下使用随机初始化的 Hugging Face LlamaForCausalLM（eager 注意力），
无需下载权重。双方使用相同输入和参数，逐项检查 RoPE、RMSNorm、SwiGLU、
注意力、解码层、logits、移位交叉熵、参数梯度、一次 AdamW 更新和缓存解码。
绝对与相对容差均为 1e-5。参见 [对齐测试](tests/alignment/test_llama.py)。

若已有标准 Hugging Face LLaMA 实例 `hf_model` 和对应的输入 ID，可直接转换。

```python
from minillm.models import MiniLLM, ModelConfig

model = MiniLLM(ModelConfig.from_hf(hf_model.config))
model.load_hf_weights(hf_model.state_dict())
logits = model.eval()(input_ids)
```

仅支持无偏置、无注意力 dropout、无 RoPE 缩放、独立输出权重的标准 SiLU 架构。
转换处理模型参数，不转换分词器。自定义词表请使用对应分词器和张量接口。
自研模型的文本接口使用项目自带的 259 项字节词表。Qwen3 使用其原生分词器。

## Qwen3-0.6B 与 Flink 垂类训练

[数据说明](data/bigdata/README.md) · [训练配置](configs/training/qwen3.yaml) · [逐题对比](reports/qwen3-flink-sft.json)

在仓库根目录执行以下命令。原文已随项目提供，下载脚本只补齐缺失文档并校验摘要。
默认加载 Qwen/Qwen3-0.6B，可用 --model 指向本地的完整基座目录。

```bash
python -m pip install -e '.[qwen3]'
python scripts/download_flink.py
python -m minillm.data.builder
python scripts/train_qwen3.py --output outputs/qwen3-run
python scripts/evaluate_qwen3.py outputs/qwen3-run
python scripts/infer_qwen3.py 'Flink 如何选择状态后端？' --model outputs/qwen3-run
```

默认仅执行一轮 SFT。训练命令额外指定 --cpt 会先在全部训练文本上做 LoRA 继续预训练，
指定 --dpo 会在 SFT 后用偏好对训练。DPO 更新前计算固定参考模型的对数概率差。
使用新的输出目录可避免覆盖现有适配器。默认 CPU FP32，完整基座单独存放。
输出包含 PEFT 适配器、分词器和 metrics.json。若基座位置变化，在推理或评测时传入
`--base-model /path/to/Qwen3-0.6B`。

```python
from minillm import AutoModel, Trainer, LLM, Evaluator

model = AutoModel.from_pretrained("Qwen/Qwen3-0.6B")
trainer = Trainer(model)
trainer.sft("data/bigdata/sft/train.jsonl", use_lora=True, rank=8, alpha=16, batch_size=2)
trainer.save("outputs/flink-adapter")
llm = LLM("outputs/flink-adapter")
print(llm.generate("Flink 窗口如何增量聚合？", max_new_tokens=64))
```

使用原生聊天模板关闭思考模式，SFT 和 DPO 只对回答及结束符计分。
评测采用贪心生成，最多 32 个新 token。answer_loss 按参考答案 token 加权，
exact_match 比较去除首尾空白的字符串。逐题报告来自 CPU 上的单轮 SFT，
未加入 CPT 或 DPO。验证集与测试集各仅 6 题，部分输出被长度上限截断。
测试集损失从 6.585 降到 4.444，完全匹配均为 0/6，模型仍会编造方法名。

### 从领域文档构建 CPT 分片

使用 [Flink 清单](configs/data/flink.yaml) 构建独立的段落版语料，原有逐行数据集保持不变。
在仓库根目录执行，输出目录需为新路径。

```bash
python scripts/download_flink.py
python -m minillm.data.corpus configs/data/flink.yaml --output outputs/flink-paragraphs
```

导入自己的本地 UTF-8 文档时可另建 YAML 清单。path 相对于清单目录，source 默认为 path，
可选 sha256 用于校验原文件。每个来源只列一次，按文档指定 train、validation 或 test。
仅需训练集时可省略其余两组。

```yaml
shard_size: 256
documents:
  - path: raw/operations.md
    source: operations-v1
    split: train
  - path: raw/incidents.txt
    split: test
```

- Markdown 清洗常见页头、注释、围栏代码块和链接标记，纯文本保留标记。
  按空行分段，长段优先在标点或空格处切分，筛选 25 至 400 字符的中英文片段。
- 按 NFKC、大小写和标点归一化去重。相同片段按 test、validation、train 顺序保留，
  同组优先保留清单靠前的来源。不同切分、改写和语义重复仍需复核。
- 训练数据位于 `cpt/train/part-*.jsonl`，每片最多 shard_size 条，默认 10000 条。
  保留集写入 `cpt/validation.jsonl` 和 `cpt/test.jsonl`。manifest.json 记录配置和源文件摘要、
  各组数量及逐文档保留、过滤和重复片段数。源文档逐个读入，去重摘要常驻内存。
- 已有完整 LoRA 训练目录时，可在下文增量训练命令中使用
  `--incoming outputs/flink-paragraphs --cpt`。这里只生成 CPT 数据，沿用上一轮 SFT 保留集。
  同一批文档换切分方式后可能再次计为新增，请核对历史训练来源。

### Flink 扩展语料与合并审核

[扩展清单](configs/data/flink-expanded.yaml) 保留原有 11 份文档的分组，新增 35 份训练文档。
在仓库根目录校验原文、构建段落和合并三批候选问答。下列输出请使用新路径。

```bash
python scripts/download_flink.py --expanded
python -m minillm.data.corpus configs/data/flink-expanded.yaml --output outputs/flink-expanded
python -m minillm.data.review draft outputs/flink-expanded data/bigdata/candidates.tsv --also data/bigdata/expanded.tsv --also data/bigdata/engineering.tsv --output outputs/flink-combined.tsv
```

扩展版共 1451 条训练段落，包含原段落版的 415 条，验证和测试仍为 117 和 88 条。
这是完整语料。若历史训练使用旧逐行切分，增量训练的精确去重可能无法识别重新分段的同一内容。
合并审核表共 106 条待审问答，其中 [73 条工程场景题](data/bigdata/engineering.tsv) 覆盖状态恢复、内存排查、窗口、数据源、Table API、SQL 模式识别、故障重启、火焰图排障和检查点调优。新增的 18 题已通过[规则检查](reports/flink-engineering-v4.json)，仍需人工审核。
命令支持重复传入 `--also`。问题重复、回答为空或引文无法唯一定位时停止生成。
可用下列命令复现[合并检查报告](reports/flink-combined-v1.json)。

```bash
python -m scripts.check_flink_qa check outputs/flink-expanded outputs/flink-combined.tsv --shared-evidence --output outputs/flink-combined-v1.json
```

106 条均通过来源与规则检查，仍为 pending。shared_evidence 按审核表数据行从 1 编号，
列出共用同一段原文的题组。请成对复核多表连接（21、63）、火焰图（29、95）、
输出缓冲（52、53）、聚合过滤（61、62）、屏障对齐（98、99）和检查点并发（104、105）。
共用证据不计为重复问题。人工审核后再导出，使用同一扩展语料目录。

### Flink 1.20 问答语义复核

[AI 复核后的待审表](reports/flink-semantic-v1.tsv) 保留全部 106 条的顺序和原始证据。
逐题对照本地训练语料，修订 7 条，其余 99 条沿用原文。未运行 Flink 验证行为。
人工审核时请复制这份表填写 reviewer 和 status，重新生成 draft 会丢失以下修改。

| 题号 | 修订依据 |
|---|---|
| 3 | 减少备份量是可能的收益。结合第 41 题，合并后还可能重传旧状态。 |
| 13 | 补充 key-groups 数量限制，解释为何要提前规划扩容上限。 |
| 16 | 区分参与计算和直接透传时间属性。 |
| 17 | 明确两阶段优化可用但尚未开启，才讨论计划中的建议。 |
| 28 | 将可重现性限定为消除实际运行时间的影响。 |
| 76 | 第 1 题说明默认未启用周期性检查点。此处明确已启用且沿用默认并发和等待设置。 |
| 97 | 首个屏障持续迟到提示优先检查反压，单一指标不能确定根因。 |

六对共用证据的题目均保留。21/63 分别考查默认顺序和调优，29/95 考查采样合并和热点稀释，
52/53 考查吞吐和延迟，61/62 考查过滤时机和列引用限制，98/99 考查指标定义和通道阻塞，
104/105 考查并发开销和手动保存点。若另行划分数据集，同源题应放在同一分组。

### 当前共 500 条候选，分七张表审核

新增的[故障恢复、调优与 SQL 场景题](data/bigdata/reliability.tsv)包括重启与故障诊断 10 题、
状态恢复和性能调优 10 题、Top-N 及窗口 SQL 20 题。所有题目均为依据本地文档编写的待审场景，未经集群实测。

在新目录生成全部审核表并查看进度。若已经在审核上一版六张表，只需将新生成的
`reliability.tsv` 放入使用相同 expanded 语料的旧审核目录，保留原有审核记录。

```bash
python -m scripts.prepare_flink_review --all-batches --output outputs/flink-review-500
python -m scripts.export_flink_review outputs/flink-review-500 --dry-run
```

[本批检查报告](reports/flink-reliability-v1.json)覆盖 40 条不同的训练段落，没有触发问答规则警告。
本批与旧题及评测题无归一化重复。全部 38 对相似项中有 1 对涉及新表，
reliability 第 31 题和 expanded 第 24 题都列出了窗口函数，但分别考查窗口关联与窗口聚合。
请重点核对 SESSION 在两类操作中的支持范围。相似度检查无法排除语义重复。

### 复现六张表的 460 条候选

新增的[工程实践题](data/bigdata/practice.tsv)包含算子和集群测试 13 题、ETL 与双流处理 16 题、
事件驱动应用 5 题、SQL 窗口 6 题。全部使用 expanded 训练分区的本地文档，未在集群实测。
[检查报告](reports/flink-practice-v1.json)记录了 40 条独立证据段落，规则未标记异常，所有新题均待人工审核。

在新目录生成全部六张表并预览审核进度。已有五表审核进度时，可以只把新目录中的
`practice.tsv` 复制到使用相同 expanded 语料的原审核目录，保留其他表。导出工具自动识别第六张表。

```bash
python -m scripts.prepare_flink_review --practice --output outputs/flink-review-460
python -m scripts.export_flink_review outputs/flink-review-460 --dry-run
```

加上 `--practice` 后，脚本会将新题与原五表、已有 SFT 各分区及所有 Flink 评测题做归一化查重，
并在相似度报告中纳入应用题。当前 37 对相似项中，30 对来自原筛查，7 对涉及与训练共享主题的应用题，
没有涉及新表的相似对。字符相似度无法排除语义重复。省略该选项仍可复现原来的 420 条实验。

### 原五表的 420 条候选

[部署与运维候选](data/bigdata/deployment.tsv) 新增 40 条，分别覆盖 Kubernetes HA 和 ZooKeeper HA 各 5 条、
YARN 9 条、升级迁移 8 条、监控告警 13 条。它们是依据文档编写的场景，未在集群复现。

[本批清单](configs/data/flink-deployment.yaml) 中 source 和 sha256 对应 AI 改写的本地笔记，
upstream 和 upstream_sha256 对应查阅的官方文档及其摘要。升级题使用升级指南，未使用验证集中的
savepoints.md。YARN 指南对 yarn.application-attempts 的默认值有不同描述，第 14 题只考查
YARN 集群上限对应用配置的约束。人工审核时请核对目标部署版本。

```bash
python -m minillm.data.corpus configs/data/flink-deployment.yaml --output outputs/flink-deployment
python -m minillm.data.review draft outputs/flink-deployment data/bigdata/deployment.tsv --output outputs/flink-deployment.tsv
python -m scripts.check_flink_qa check outputs/flink-deployment outputs/flink-deployment.tsv --shared-evidence --output outputs/flink-deployment.json
```

[本批检查报告](reports/flink-deployment-v1.json) 核对了 40 条笔记和对应候选。审核时请区分
第 3 题的 kubernetes.cluster-id 与第 15 题由 YARN 部署管理的 high-availability.cluster-id。
所有候选仍待人工审核，分别使用对应的语料和审核表导出获批项。

### 生成 420 条候选的修订审核表

从仓库根目录运行，指定一个尚不存在的目录，避免覆盖人工审核进度。

```bash
python -m scripts.prepare_flink_review --output outputs/flink-review-420
```

命令重建 expanded、connectors、lakehouse、diagnosis、deployment 五份语料和对应的同名 TSV，
校验训练证据、来源和问答规则，并生成修订后的相似度报告 `overlap.json`。
人工审核请使用新目录里的 TSV。新表包含[相似题修订](reports/flink-revisions-v1.json)和[其余候选修订](reports/flink-revisions-v2.json)。
五张表审核后可合并成一份正式增量集。每条通过的问答要填写 reviewer，并将 status 设为 approved。
命令跳过 pending 和 rejected，逐表核对训练证据，检查跨表重复及与已有 SFT、Flink 评测题的归一化问题重合。
没有获批记录时不会生成增量目录。已有历史增量时，用 `--existing` 指向包含完整历史训练集及保留集的数据目录。

```bash
python -m scripts.export_flink_review outputs/flink-review-420 --output outputs/flink-approved-delta
```

同一批表可以分多轮审核，保留上轮的 approved 记录。首轮可直接用 `--dry-run` 预览。
后续将 `--existing` 指向已完成训练的上一轮 `update/` 目录。以下示例假设流水线输出在 `outputs/round-1`。

```bash
python -m scripts.export_flink_review outputs/flink-review-420 --existing outputs/round-1/model/update --skip-trained --dry-run
python -m scripts.export_flink_review outputs/flink-review-420 --existing outputs/round-1/model/update --skip-trained --output outputs/flink-delta-2
```

预览按表统计待审（pending）、拒绝（rejected）、与历史相同（trained）和可新增（new）的记录，不写文件。
工具按 manifest.json 校验 history.sqlite 的摘要，再核对完整 SFT 历史，包括本轮未回放的旧样本。
默认遇到历史重复问题即报错。`--skip-trained` 只跳过问题和答案去除首尾空白后均与历史一致的记录。
同题改答、仅归一化后相同的问题、跨表重复、与保留集或评测题重合仍会阻止导出。
历史来自指定目录，预览无法确认对应的模型是否已训练完成或激活。

例如审核完 expanded.tsv 后，可按如下命令导出已获批的记录。

```bash
python -m minillm.data.review export outputs/flink-review-420/expanded outputs/flink-review-420/expanded.tsv --existing data/bigdata --output outputs/flink-expanded-approved
```

[AI 复核覆盖清单](reports/flink-review-coverage.json) 按表记录题号范围（从 1 开始，含两端）和修订表的 SHA-256。
首批 106 条与相似题复核的 43 条重合 5 条，去重后覆盖 144 条。
本次逐题对照其余 276 条的本地证据，修订 20 条回答。累计覆盖 420 条，未经集群实测，全部仍待人工审核。

| 审核表 | 本次补查 | 本次修订题号 | 核对重点 |
|---|---:|---|---|
| expanded | 129 | 140、157、189、217、228、246 | RocksDB 限制、迟到数据、分桶、slot 估算和列表状态 |
| connectors | 35 | 5、9、11 | 读取停止条件、分区发现和水位线空闲超时 |
| lakehouse | 40 | 3、11、22、26 | 快照恢复、启动模式、幂等写入与 UPSERT 前提 |
| diagnosis | 36 | 12、13、31 | 检查点失败计数与忙碌时间采样 |
| deployment | 36 | 8、13、35、39 | ZooKeeper 配置、YARN 虚拟核和监控指标单位 |

最新表有 30 对达到下节的相似度阈值。相比上轮增加 connectors 第 4、5 题。
两题都涉及停止位点，分别考查 setBounded 和 setUnbounded，建议放在同一分区。

上一轮对照下节初筛的 43 条候选与本地证据，保留所有问题，修订了以下 8 条回答。

| 审核表和题号 | 修订重点 |
|---|---|
| expanded 77、139 | 补充大量状态下调节写缓冲区的前提，限定键比较的适用范围 |
| expanded 169、170 | 分清写入快照与故障恢复时状态句柄的传递方向 |
| expanded 197、198 | 写全 TTL 更新策略枚举，区分读取是否延长有效期 |
| diagnosis 36 | 区分生产者与消费者的指标注册开关 |
| deployment 10 | 补充 ZooKeeper 默认服务名及改名后客户端的配置要求 |

上一轮修订后 29 对达到筛查阈值，仅 expanded 第 77、4 题不再触发。两题分别考查写缓冲区和定时器，
原先共有的配置项前缀拉高了相似度。相似对数不能作为答案质量指标。

### 420 条候选的相似问答复核

在仓库根目录运行以下命令，输出文件须为新路径。脚本按五张审核表的顺序读取候选，
前 106 题使用 AI 复核稿。报告中的 `expanded:151` 表示合并后 260 条表的第 151 题，题号从 1 开始，不计表头。

```bash
python -m scripts.flink_overlap --output outputs/flink-overlap-v1.json
```

[相似问答报告](reports/flink-overlap-v1.json) 比较了候选之间的问答，以及候选与原 SFT 三个分区、
三套评测题共 75 条参考问答。去掉常见题目前缀后，分别计算归一化问题和答案的相邻字符对集合的 Dice 系数。
问题得分至少 0.50、答案至少 0.55 或两者之和至少 0.75，满足任一条件就列出。按两项之和降序排列。

共标出 30 对，其中候选内部 25 对，涉及 SFT 训练题 5 对。验证、测试和评测题均未达到阈值。
阈值用于安排复核顺序，无法排除措辞差异较大的同义题。脚本不修改审核状态，也不自动删题。

- expanded 第 197、198 题对读取是否延长 TTL 有相反要求，建议成对保留并放在同一数据分区。
- expanded 第 77、151 题共用写缓冲区参数，分别考查调优方向和默认值。
- expanded 第 9、195 题与原训练第 11、19 题分别涉及相同的分区和聚合知识。若保留，建议只用于训练。
- deployment 第 10 题和 diagnosis 第 39 题都涉及 Kerberos 服务名，审核时注意区分 ZooKeeper 和 Kafka 的配置键。

### 生产故障诊断（40 条）

新增 [40 条排障问答](data/bigdata/diagnosis.tsv)，包括检查点监控和失败处理 14 条、内存与 OOM 13 条、
反压定位 7 条和 Kafka 异常 6 条。这些问题由文档推演，未在生产集群复现。

[排障清单](configs/data/flink-diagnosis.yaml) 中 source 和 sha256 对应本地 AI 改写的笔记，
upstream 和 upstream_sha256 对应查阅的官方文档及当时的摘要。39 段笔记仅作本批证据，
未划分独立评测集。[检查报告](reports/flink-diagnosis-v1.json) 的第 10、11 题共用同一段资料，
分别考查 JobManager 故障转移和失败样本对 Summary 统计的影响。

```bash
python -m minillm.data.corpus configs/data/flink-diagnosis.yaml --output outputs/flink-diagnosis
python -m minillm.data.review draft outputs/flink-diagnosis data/bigdata/diagnosis.tsv --output outputs/flink-diagnosis.tsv
python -m scripts.check_flink_qa check outputs/flink-diagnosis outputs/flink-diagnosis.tsv --shared-evidence --output outputs/flink-diagnosis.json
```

审核时请回查上游资料，特别注意第 38、40 题涉及旧版 Kafka API。第 35 题考查 Sink 最近一次发送耗时，
与上一批的 Source 事件时间延迟指标含义不同。审核表与对应语料目录配对使用，逐批导出获批项。

### 数据湖与 CDC 排障（40 条）

[数据湖与 CDC 候选](data/bigdata/lakehouse.tsv) 包括 MySQL CDC 15 条、Paimon Pipeline 7 条、
Iceberg 写入 10 条和 Kafka 排障 8 条。题目为按文档编写的场景，未在生产集群复现。

本批证据为[中文笔记](data/bigdata/notes)，由 AI 根据文档改写。
[清单](configs/data/flink-lakehouse.yaml) 中 source 和 sha256 标识仓库中的笔记，
upstream 和 upstream_sha256 标识查阅的官方文档及当时的文件摘要。
[检查报告](reports/flink-lakehouse-v1.json) 只核对本地笔记，人工审核时还须回查上游，
尤其注意区分 Flink CDC Pipeline 连接器与原生表格式的语义。请勿将同源笔记作为独立评测题。

```bash
python -m minillm.data.corpus configs/data/flink-lakehouse.yaml --output outputs/flink-lakehouse
python -m minillm.data.review draft outputs/flink-lakehouse data/bigdata/lakehouse.tsv --output outputs/flink-lakehouse.tsv
python -m scripts.check_flink_qa check outputs/flink-lakehouse outputs/flink-lakehouse.tsv --shared-evidence --output outputs/flink-lakehouse.json
```

### 前两张审核表（300 条）

下节的 260 条使用原扩展语料。另有 [40 条连接器候选](data/bigdata/connectors.tsv)，按
[独立清单](configs/data/flink-connectors.yaml) 固定 Kafka 连接器 v3.3.0 和 Flink release-1.20.0
格式文档的来源与摘要。两批分别生成审核表、核对原文和导出，避免改变历史训练清单。

```bash
python scripts/download_flink.py --connectors
python -m minillm.data.corpus configs/data/flink-connectors.yaml --output outputs/flink-connectors
python -m minillm.data.review draft outputs/flink-connectors data/bigdata/connectors.tsv --output outputs/flink-connectors.tsv
python -m scripts.check_flink_qa check outputs/flink-connectors outputs/flink-connectors.tsv --shared-evidence --output outputs/flink-connectors.json
```

新增语料清洗后有 120 个训练段落，无独立验证或测试分区。原文含历史 API 迁移说明，未审核全文前不宜直接用于继续预训练。
[本批报告](reports/flink-connectors-v1.json) 覆盖 KafkaSource 与 KafkaSink（29 条）、
Debezium 变更事件（9 条）和 Parquet 文件格式（2 条）。故障场景由文档推演，未在集群复现。
第 27～29 题共用同一段事务说明，分别考查数据可见性、事务 ID 隔离和超时预算。

运行 `python -m unittest tests.test_qa_rules` 可复核五批共 420 条候选与原 SFT 数据和三套评测题的归一化查重结果。
所有候选仍为 pending，近义问题和适用版本需人工审核。

### 扩展语料待审表（260 条）

[架构与执行计划候选表](data/bigdata/architecture.tsv) 新增 39 条，覆盖集群与资源调度（13 条）、
算子链与分区（7 条）、状态初始化与重分配（7 条）、DataStream 与序列化（6 条）、
拓扑定位与 SQL 执行计划（6 条）。[本批报告](reports/flink-architecture-v1.json) 中第 16、17 题
分别处理全局禁用链接与局部新建算子链，第 25、26 题分别讨论 Union 重分配和元数据开销。

有扩展语料后可直接重建全部候选，无需逐节运行后面的历史批次命令。
使用新输出路径。前 106 条取自 AI 复核稿，若已有本地人工审核结果，请单独保留。

```bash
python -m minillm.data.review draft outputs/flink-expanded data/bigdata/streaming.tsv \
  --also data/bigdata/operations.tsv --also data/bigdata/lifecycle.tsv \
  --also data/bigdata/architecture.tsv --output outputs/flink-additions-154.tsv
( set -C; cat reports/flink-semantic-v1.tsv > outputs/flink-260.tsv && tail -n +2 outputs/flink-additions-154.tsv >> outputs/flink-260.tsv )
python -m scripts.check_flink_qa check outputs/flink-expanded outputs/flink-260.tsv --shared-evidence --output outputs/flink-260.json
```

全部候选仍为 pending。人工复核时请将第 10、223 题放在一起，核对 ResourceManager 的一般职责与
standalone 模式下的资源限制。只从审核后的最新表导出获批项。

### 合并双流关联、动态表和 SQL 调优问答

[新增候选表](data/bigdata/streaming.tsv) 包含 10 条窗口与区间关联题、8 条动态表题和 13 条 SQL 调优题。
[本批检查报告](reports/flink-streaming-v1.json) 中第 17、18 题分别考查 Upsert 的组合键和更新消息，
第 24、25 题分别考查分桶去重的正确性和桶数设置。

以下命令使用新输出路径，保留上一轮 7 处修订并追加 31 条候选。

```bash
python -m minillm.data.review draft outputs/flink-expanded data/bigdata/streaming.tsv --output outputs/flink-streaming-v1.tsv
( set -C; cat reports/flink-semantic-v1.tsv > outputs/flink-137.tsv && tail -n +2 outputs/flink-streaming-v1.tsv >> outputs/flink-137.tsv )
python -m scripts.check_flink_qa check outputs/flink-expanded outputs/flink-137.tsv --shared-evidence --output outputs/flink-137.json
```

137 条均待人工审核。测试按归一化问题与现有 SFT 三个分区以及 flink、flink_holdout_v1、
flink_extra_v1 三套评测题查重，仍需人工检查近义题。审核后从合并表导出，避免重复导入旧批次。

### 合并状态后端、反压和故障恢复问答

[运维候选表](data/bigdata/operations.tsv) 新增 40 条。第 1～10 题涉及状态读写和增量快照，
第 11～21 题涉及内存及计时器，第 22～29 题涉及 Changelog、反压和容量规划，
第 30～40 题涉及压缩、本地恢复和重启策略。[本批检查报告](reports/flink-operations-v1.json)
中第 7、8 题对比网络与 CPU 或 IO 瓶颈，第 17、18 题区分固定预算与手动管理列族内存。

沿用上一节的 137 条待审表，追加新题并核对全部 177 条。保留原表以便追溯。

```bash
python -m minillm.data.review draft outputs/flink-expanded data/bigdata/operations.tsv --output outputs/flink-operations-v1.tsv
( set -C; cat outputs/flink-137.tsv > outputs/flink-177.tsv && tail -n +2 outputs/flink-operations-v1.tsv >> outputs/flink-177.tsv )
python -m scripts.check_flink_qa check outputs/flink-expanded outputs/flink-177.tsv --shared-evidence --output outputs/flink-177.json
```

人工复核时请留意第 106 题和第 166 题。前者考查恢复后为什么需要预留资源，后者追问如何估算追赶积压的资源需求。
从最新合并表审核后导出，避免重复导入前几批。

### 合并窗口、TTL、定时器、数据倾斜和一致性问答

[本批候选表](data/bigdata/lifecycle.tsv) 新增 44 条，其中窗口 18 条、状态 TTL 14 条、
定时器 6 条、数据倾斜 2 条、一致性 4 条。[本批检查报告](reports/flink-lifecycle-v1.json)
中的第 43、44 题对比开启精确一次检查点和关闭检查点时客户端读取 SQL 结果的差异。

从扩展语料和仓库里的待审表直接重建 221 条候选，无需生成前两轮中间表。
使用新的输出路径。前 106 条沿用 AI 复核稿，已有的本地人工编辑需要另行保留。

```bash
python -m minillm.data.review draft outputs/flink-expanded data/bigdata/streaming.tsv --also data/bigdata/operations.tsv --also data/bigdata/lifecycle.tsv --output outputs/flink-additions-115.tsv
( set -C; cat reports/flink-semantic-v1.tsv > outputs/flink-221.tsv && tail -n +2 outputs/flink-additions-115.tsv >> outputs/flink-221.tsv )
python -m scripts.check_flink_qa check outputs/flink-expanded outputs/flink-221.tsv --shared-evidence --output outputs/flink-221.json
```

合并表中第 130、131、217 题共用同一段 DISTINCT 拆分原文，分别考查计数正确性、桶数配置和热点分散。
人工审核时请一起检查这三题的覆盖范围。全部 221 条仍为 pending，完成审核后再导出获批项。

### 用本地 Qwen3 批量生成 Flink 待审题

先构建上节扩展语料。指定本地基座或适配器目录，从清洗后的训练段落中出题。
下面的命令选取架构文档中前 10 个符合长度、标点和中文内容要求的段落。

```bash
python scripts/generate_flink_qa.py outputs/flink-expanded --model /data/minillm-zhang/Qwen3-0.6B \
  --source flink-architecture --limit 10 --batch-size 10 --output outputs/ai-review
```

- 去掉 `--source` 可遍历全部训练来源。用 `--offset` 跳过已处理的合格段落，
  `--limit` 控制本次处理段落数，`--batch-size` 控制推理批量。默认在 CPU 上运行。
  每批使用新输出目录，重复传入 `--exclude 上一批/review.tsv` 排除已生成题目。
- 模型直接生成问句时，答案草稿为原段落。若模型复述成陈述句，则尝试从复述和原段落中
  找出共同出现的技术名词，在原句中挖空，以原词为答案。模型输出不会直接作为事实依据。
- 工具按归一化问题检查本批、已有问答和偏好数据、候选表及仓库 Flink 评测题。
  默认已有数据目录为 data/bigdata，可用 `--existing` 更换。规则无法排除近义重复或保证问题可答。
- review.tsv 仅包含待审项，audit.jsonl 记录逐段模型输出和筛选结果，summary.json 统计本次处理量。
  按下节规则复核问题和回答后，将 review.tsv 交给 `minillm.data.review export`。
  先确认原文足以回答问题，再删去答案中的无关内容。填空题还要检查答案是否唯一。

[本地 Qwen3-0.6B 试跑审核表](reports/flink-ai-review.tsv) 有 1 个直接问句和 7 个填空题，
另有 2 段未产生候选。首题原文只提到支持独立集群，未说明如何配置，建议改写或拒绝。
这批题未加入训练集。

### 让另一个模型评审候选问答

以上节生成目录为输入，在人工编辑前运行评审。默认加载本地 Qwen3 基座或 LoRA 目录。
示例使用已有的 Flink 适配器。模型路径或名称须与出题模型不同，别名或权重副本仍需自行核实。

```bash
python scripts/judge_flink_qa.py outputs/flink-expanded outputs/ai-review \
  --judge outputs/qwen3-bigdata --output outputs/ai-scored
```

脚本检查语料摘要、来源、证据、重复问题和待审状态，新生成的候选表还校验文件摘要。
评审分别判断证据是否足以回答、答案事实是否有依据、回答是否切题完整。
每项交换 A/B 标签复核一次。本地模型比较下一词元 A、B 的分数。两次均肯定记 1 分，
均否定记 0 分，判断矛盾记 uncertain 且不加分。scores.json 记录各项结果及原始行号。
review.tsv 按总分降序排列，同分维持原顺序。所有记录仍为 pending，人工审核后再按下节导出。

两个命令都可单独加 `--endpoint` 指定完整 HTTPS 对话接口，模型参数改填服务端模型名。
接口接收 model、messages、temperature 和 max_tokens，返回 choices[0].message.content。
可通过环境变量 `MINILLM_QA_API_KEY` 提供 Bearer 令牌。仅对可信且允许接收这些数据的服务使用。
生成阶段每段发送一次原文，评审阶段每题发送六次问题、答案及证据。评审接口必须只返回 A 或 B。
接口异常或格式错误会中止运行，请排查后换新输出目录重试。

[本地试跑报告](reports/flink-judge-v1.json) 使用同一 Qwen3-0.6B 基座上的不同权重。
8 条均获 3 分，包括原文缺少配置步骤的首题。该评审模型未能区分本批质量，
请逐条核查，不应将分数当成人工批准。

### 校准 Flink 问答评审模型

[评审基准 v1](configs/evaluation/judge_flink_v1.yaml) 包含 8 对人工编写的对照答案。
每对共用问题和原文证据，分别提供一条正确答案和一条缺陷答案。事实错误、虚构 API、
答非所问和遗漏必要信息各 2 对。运行前自动核对本地文档引文。评审时每次只提供一个答案，
隐藏标签、错误类别和另一条答案。不要将对照答案加入训练集。

```bash
python scripts/calibrate_flink_judge.py --judge /data/minillm-zhang/Qwen3-0.6B --output outputs/judge-base.json
python scripts/calibrate_flink_judge.py --judge outputs/qwen3-bigdata --output outputs/judge-lora.json
```

支持用 `--suite` 指向同结构的 YAML，`--device` 选择本地设备。显式使用 `--endpoint`
将按上节协议发送评审数据，每对 12 次请求。请比较题集摘要和评审规则一致的报告。

- wins、ties、losses 按正确答案得分高于、等于、低于缺陷答案的题对数统计。
- thresholds 分别模拟得分至少为 1、2、3 时接收答案。recall 是正确答案中被接收的比例，
  false_accept_rate 是缺陷答案中被误收的比例，precision 是接收结果中正确答案的比例，
  没有接收结果时为 null。by_category 按缺陷类型拆分。
- zero_false_accept_cutoff 是本批未误收且至少接收一条正确答案的最低门槛。
  若为 null，说明没有符合条件的门槛。校准不会改变审核或训练设置。
- 本版问题均能由引文回答，不能测出模型识别证据不足问题的能力。题目少且正负样本各半，
  结果仅用于比较评审模型，不能据此推断实际生成候选的合格率。

[基座报告](reports/flink-judge-calibration-base.json) 和 [LoRA 报告](reports/flink-judge-calibration-lora.json)
中，各自 8 对答案均同分。只接收满分时，基座误收 8/8 条缺陷答案，LoRA 误收 6/8 条，
同时也漏掉 2/8 条正确答案。两者都没有找到零误收且能保留正确答案的门槛，仍需逐条人工审核。

### 用规则复核 Flink 候选问答

无需加载模型。以下命令校验审核表与训练语料的来源、文档摘要和段落对应关系，
再按原始行号报告可疑项。输出路径须为新文件。也可把审核表换成已人工编辑的版本。

```bash
python scripts/check_flink_qa.py check outputs/flink-expanded outputs/ai-review/review.tsv --existing data/bigdata --output outputs/qa-flags.json
python scripts/check_flink_qa.py benchmark --output outputs/qa-rule-benchmark.json
```

- unsupported_call 表示引文中找不到回答里的调用名。仅匹配带括号的调用，区分大小写，
  无法验证类归属、签名或 API 在其他版本是否存在。
- 数值检查支持常见时间单位换算、毫秒参数、部分容量和数量表达式。其他单位不做等价换算。
  missing_topic、missing_unit 和 procedure_not_shown 分别提示关键词缺失、单位不符和缺少操作依据。
  填空题检查填回答案的句子是否可在引文中找到。
- 对本批及已有 SFT 训练问题归一化后比较。duplicate 表示同题同答，possible_conflict
  表示同题不同答，也可能只是表达方式不同。related 是同批关联行号，in_history 标记历史命中。
- 使用模型评审时 scores.json 的 rule_flags 也会列出单条检查结果。规则不改变模型分数、
  审核状态或导出条件。请逐条复核，尤其是条件、否定和优先级关系。

[对照测试](reports/flink-rule-calibration-v1.json) 中 8 条正确答案均未标记，8 条缺陷答案标出 7 条，
遗漏了作业级与集群级重启策略优先级颠倒的答案。将无标记视为接收时，误收率为 12.5%。
规则开发时查看过这些题，数据仅用于回归检查。[候选表实测](reports/flink-rule-review-v1.json)
标出了第 1 条独立集群问题缺少配置步骤的风险。

### 从 CPT 训练段落制作和审核 SFT 问答

先按上节构建段落语料，再用 [Flink 候选表](data/bigdata/candidates.tsv) 生成审核表。
候选表为 UTF-8 TSV，三列依次为训练段落中的连续引文 quote、问题 prompt 和回答 response。
每条引文必须唯一匹配一个清洗后的训练段落。工具会补全段落、来源和源文件摘要。

```bash
python -m minillm.data.review draft outputs/flink-paragraphs data/bigdata/candidates.tsv --output outputs/flink-review.tsv
```

逐条对照 evidence 和来源文档审核事实、适用版本和回答完整性，可编辑问题与回答。
保留待审项为 pending，拒绝项改为 rejected，通过项填写 reviewer 并将 status 改为 approved。
保存为同样的 TSV 格式。编辑已通过的问答后需重新人工审核。程序只核对证据与语料是否一致，
无法判断答案是否正确或验证审核人身份。

```bash
python -m minillm.data.review export outputs/flink-paragraphs outputs/flink-review.tsv --existing data/bigdata --output outputs/flink-sft-delta
```

导出仅包含 approved 项，保留来源和审核字段。按上节归一化规则检查本批问题及
`--existing` 指定数据集的 SFT 训练、验证、测试问题。请提供完整历史数据集，另行复核近义问题。
没有批准项或校验失败时不导出。两个命令均需使用新输出路径。
导出目录可直接作为增量训练的 `--incoming outputs/flink-sft-delta`。

### 数据集快照与模型溯源

训练前可将数据复制到独立目录。输出路径须在源目录之外且尚不存在。
下面第一组命令保存并校验当前语料。

```bash
python -m minillm.data.snapshots create data/bigdata outputs/datasets/flink-v1
python -m minillm.data.snapshots verify outputs/datasets/flink-v1
```

更新源数据后，指定父快照创建下一版。diff 只显示有变化的文件及其前后摘要、行数和来源统计。

```bash
python -m minillm.data.snapshots create data/bigdata outputs/datasets/flink-v2 --parent outputs/datasets/flink-v1
python -m minillm.data.snapshots diff outputs/datasets/flink-v1 outputs/datasets/flink-v2
```

- 快照复制 CPT、SFT、DPO 的训练文件或分片、验证和测试 JSONL 及根目录已有的 manifest.json。
  dataset.json 记录源目录绝对路径、父版本和文件清单，清单与路径、父版本共同决定快照版本。
  每版完整复制，请另存原始文档和增量历史库。校验用于发现意外改动，不能防止有人重写清单。
- 普通训练将配置的 dataset 指向完整快照。增量训练可单独快照新增数据目录并用作
  `--incoming`。训练启动时自动检查 dataset.json，增量续训仍沿用本轮 update 目录。
  请保持快照目录和文件不变。旧版无快照的数据目录仍可使用。
- 新训练的 metrics.json 中 dataset 记录本轮实际训练分片及 SFT 保留集的摘要，
  对应注册表 list 的 dataset_version。snapshot 表示普通训练的输入快照或增量轮次的新增快照，
  parent_dataset 记录上一轮实际数据版本。去重和回放后的文件可在 update 目录查看。
  旧模型缺失的版本信息不会自动补齐。

### Flink 全量领域继续预训练

使用 [CPT 配置](configs/training/flink-cpt.yaml) 从 Qwen3-0.6B 基座开始。首次运行使用新目录。

```bash
python -m minillm.data.corpus configs/data/flink-expanded.yaml --output outputs/flink-cpt-data
mkdir outputs/flink-cpt-data/sft
cp data/bigdata/sft/validation.jsonl data/bigdata/sft/test.jsonl outputs/flink-cpt-data/sft/
python -m scripts.train_qwen3 --config configs/training/flink-cpt.yaml --model /data/minillm-zhang/Qwen3-0.6B --cpt-only
```

`--cpt-only` 仅在训练分片上进行语言建模，保留 SFT 验证和测试问答用于衡量迁移效果。
它与 `--cpt`、`--dpo`、`--incremental-from` 互斥。原有 `--cpt` 仍依次训练 CPT 和 SFT。
该配置用 CPU 和 LoRA 训练一轮，6 个分片共 1451 条，批大小 4，共 363 步。
每 20 步保存断点，每 40 步以及最后一步按 SFT 验证集回答损失选取 best。
中断后仅重跑最后一条命令并追加 `--resume`，保持数据、配置和模型路径不变。
最终适配器与评测结果保存在 `outputs/flink-cpt-full`。验证与测试各只有 6 道问答，
需结合独立专业题评测判断是否适合发布。

[全量训练报告](reports/flink-cpt-full.json) 中，最终适配器与最佳适配器权重相同。
保留问答测试损失从 6.585 降至 4.635。独立评测将每套题作为一个批次，贪心生成最多 64 个新 token。

```bash
for suite in flink_holdout_v1 flink_extra_v1; do
  python -m scripts.benchmark_qwen3 outputs/flink-cpt-full --baseline /data/minillm-zhang/Qwen3-0.6B \
    --suite "configs/evaluation/$suite.yaml" --batch-suite --output "outputs/cpt-$suite.json"
done
```

| 题集 | 专业通过数（基座 → CPT） | 关键点命中 | 通用题完全匹配 |
|---|---|---|---|
| [独立题](reports/cpt-flink_holdout_v1.json) | 1 → 0 / 12 | 6 → 5 / 28 | 3 → 0 / 5 |
| [补充题](reports/cpt-flink_extra_v1.json) | 0 → 0 / 8 | 4 → 5 / 14 | 1 → 0 / 3 |

两套题均未通过质量门槛。基座的 wm-reassign 存在矛盾表述，被关键词规则误收。
CPT 后部分通用题给出了正确内容但未按要求只输出答案，另有复述问题和排序错误。
严格匹配下降不能单独证明知识遗忘。仅在小题集能放入设备内存时启用 `--batch-suite`。

### 全量 CPT 后的三组 SFT 对照

完成上节实验后，在仓库根目录运行以下命令。输出目录需为新路径。
脚本从 CPT 适配器配置读取基座路径，使用上节两份已发布报告中的基座评分作为对照。

```bash
python -m scripts.compare_flink_sft --output outputs/flink-sft-comparison
```

三组使用相同顺序的 25 条 Flink 问答，种子 42，学习率 0.0001，LoRA rank 8、alpha 16。
每组独立加载初始权重，重建 AdamW，训练一轮共 13 步。每步取两条领域问答，最后一步一条。
回放组每步另加一条[手写通用指令](data/general-replay.jsonl)，共处理 38 条，计算量和损失中领域回答的权重随之变化。
脚本检查训练问题与保留集及评测题的归一化重复，无法排除语义相似。
每组重新加载导出的适配器，计算 6 道保留题的回答损失。两套独立题各自批量生成，最多 64 个新 token。

[三组逐题报告](reports/flink-sft-comparison-v1.json) 汇总如下。质量门槛按每套题分别与原始基座比较。

| 训练路线 | 保留题损失 | 专业题通过 | 关键点命中 | 通用题完全匹配 |
|---|---:|---:|---:|---:|
| 基座 → SFT | 4.420 | 0/20 | 12/42 | 4/8 |
| CPT → SFT | 3.488 | 0/20 | 5/42 | 2/8 |
| CPT → SFT 加通用回放 | 3.510 | 0/20 | 6/42 | 5/8 |

回放组通用题多答对 3 道，但两个 CPT 分支在 io-timeout 上都给出错误的 onTimeout，
在 io-repeat 上都误称重复完成会抛出异常。三组均未达标。单次小样本结果不足以确定长期回放效果。
脚本只保存实验适配器、输入和报告，不切换活动版本。

### 420 条 Flink 待审问答的隔离增量实验

先完成上节三组 SFT 对照，使用其中仅在 25 条原始问答上微调的 base_sft 适配器。
下列命令需要一个新输出目录。若已有历史实验目录，按实际路径调整 `--parent`。

```bash
python -m scripts.experiment_flink_420 --parent outputs/flink-sft-comparison/base_sft --output outputs/flink-420-pilot
```

脚本在实验目录内重建固定版本的五张待审表，逐表校验摘要。420 条待审问答与 25 条历史问答及 13 条通用指令
按种子 42 打乱，保留原审核状态。训练前检查归一化问题与保留集、评测集的重合，并核对原验证集和测试集的来源地址，无法排除语义近似。
沿用 LoRA 权重并重建 AdamW，学习率 0.0001，批大小 8，训练一轮共 58 步。分词时只使用问题和回答。
前后两个版本均从磁盘加载，对每套题分别批量贪心生成，最多 64 个新 token，质量门槛与本轮起点比较。
实验不改正式训练集，不注册或激活适配器。请勿将实验目录作为正式增量数据源。

[首轮逐题报告](reports/flink-420-pilot-v1.json) 使用本地 Qwen3-0.6B 和 CPU。
两套题分别判定质量门槛，下表合并计数。

| 版本 | 验证 Loss | 测试 Loss | 专业通过 | 关键点命中 | 触发风险词 | 通用完全匹配 |
|---|---:|---:|---:|---:|---:|---:|
| 原始 25 题 SFT | 4.696 | 4.420 | 0/20 | 12/42 | 1/20 | 4/8 |
| 增量实验 | 3.452 | 3.422 | 0/20 | 12/42 | 3/20 | 6/8 |

两个题集均未达标。增量模型在 io-timeout 中给出错误方法 onTimeout，wm-min 中把两路水位线相加。
原测试集只有 6 题，独立专业题只涵盖异步 I/O 和水位线，尚不能判断其他新增主题的效果。
本轮同时加入领域问答和通用回放，无法将通用题的变化单独归因于其中一项。

### Flink 已学主题应用题 v1

[应用题集](configs/evaluation/flink_applied_v1.yaml) 包括 RocksDB、Checkpoint、Kafka、CDC 和 SQL 调优各 4 题，另有 5 道通用题。
专业题的 refs 指向 420 条修订表中的证据，编号从 1 开始。题目与训练集、原评测集按归一化问题查重，
知识来源与增量训练共享，单独报告，不能与原独立题合并计算泛化成绩。

```bash
python -m scripts.benchmark_qwen3 outputs/flink-420-pilot-v1/experimental-adapter \
  --baseline outputs/flink-sft-comparison-v1/base_sft \
  --suite configs/evaluation/flink_applied_v1.yaml --batch-suite --max-new-tokens 64 \
  --output outputs/flink-applied-v1.json
```

复现时将两个模型路径替换为实际实验目录。10 道指定只写数字或标识符的专业题使用 `match: exact`，
去除两端空白并做 Unicode NFKC 归一化后要求完全匹配。其余专业题按关键点和禁用词评分。
精确匹配题仍统计关键点命中，命中并不保证通过。通用题仍按完全匹配评分。阈值沿用原示例，未经校准。

| [逐题报告](reports/flink-applied-v1.json) | 专业题通过 | 关键点命中 | 通用完全匹配 |
|---|---:|---:|---:|
| 原始 25 题 SFT | 2/20 | 9/32 | 1/5 |
| 增量实验 | 2/20 | 8/32 | 2/5 |

两个版本均只通过 rocks-factory 和 cdc-progress。前者的基线回答重复题干后答出共享缓存优先，但输出被截断。
增量模型把 75000000 纳秒直接当成毫秒，未答出配置键 web.checkpoints.history。
通用题唯一变化为 control-word 从“下降”变为“下跌”，严格匹配只接受后者。该变化不足以证明通用能力改善。
每个主题仅 4 题，评测未执行真实集群操作。

### Flink 增量训练参数对照 v1

使用 [420 条待审稿实验](reports/flink-420-pilot-v1.json) 的单轮增量模型作为对照。
三组选用同一份已打乱的 458 条样本（含历史和通用回放），逐组核对文件摘要。
运行前需保留原始 25 题适配器 `outputs/flink-sft-comparison-v1/base_sft` 以及
`outputs/flink-420-pilot-v1` 中的实验输入和单轮适配器。输出目录请用新路径。

```bash
for setting in second_pass higher_lr rank16 summarize; do
  python -m scripts.flink_sweep "$setting" --output outputs/flink-sweep-v1 || break
done
```

- second_pass 从单轮增量模型再训练一轮，重建 AdamW 并沿用原样本顺序。连续两轮共 116 步，中间未保留优化器状态。
- higher_lr 从原始 25 题适配器出发，学习率由 0.0001 提高到 0.0003。
- rank16 也从原始 25 题适配器出发，将 rank 和 alpha 从 8、16 调整至 16、32，缩放系数保持为 2。
  保留原有 A、B 权重，A 的新增行随机初始化，B 的新增列置零，使训练起点的 LoRA 更新量保持不变。
- summarize 校验四份权重摘要，取固定输入顺序中前 40 条待审问答，重算训练后的回答损失。
  这批题用于观察已学样本的拟合程度，和 6 道验证题、6 道测试题分开统计。

每次运行一个训练组均执行 58 步，批大小 8，种子 42。三套题分别批量贪心解码，最多 64 个新 token。
质量门槛逐套与单轮增量对照比较。独立专业题与已学主题应用题分列，通用题汇总三套的 13 题。
所有输出仅用于本地实验，未注册或激活模型。

[参数对照逐题报告](reports/flink-sweep-v1.json) 的前三列损失均在训练结束后重算，越低越好。
对照组的生成结果沿用[单轮实验](reports/flink-420-pilot-v1.json)和[应用题报告](reports/flink-applied-v1.json)。

| 配置 | 已学 40 题损失 | 验证损失 | 测试损失 | 独立专业题 | 已学主题应用题 | 通用完全匹配 |
|---|---:|---:|---:|---:|---:|---:|
| 单轮对照 | 2.978 | 3.452 | 3.422 | 0/20 | 2/20 | 8/13 |
| 再训练一轮 | 2.714 | 3.424 | 3.437 | 1/20 | 0/20 | 7/13 |
| 学习率 0.0003 | 2.794 | 3.470 | 3.375 | 1/20 | 1/20 | 8/13 |
| rank 16 | 2.869 | 3.458 | 3.450 | 1/20 | 1/20 | 8/13 |

表中保留原规则分数。复核通过的专业题时发现两处误判。

- higher_lr 的 io-boundary 答成等待所有下游算子完成处理。证据要求水位线之前所有输入的结果都已发出。
- rank16 的 rocks-factory 答成由工厂配置决定优先级，与共享管理覆盖工厂设置的证据相反。

再训练一轮和 rank16 均正确算出 io-buffer 的 120 条，但三个新组都丢失了对照组答对的 cdc-progress。
三组在已学样本上损失都下降，验证和测试的变化方向不一致，均未达到发布门槛。
单次种子、小规模保留集和关键词误判限制了结论，尚无证据表明单纯延长训练或扩大 rank 可以稳定改善专业问答。

### Qwen3-0.6B 和 Qwen3-1.7B 原始模型对照

本轮使用两个 Qwen3 指令模型，均未加载项目的 LoRA，也未执行本轮领域训练。
这里用的模型名称不带 `-Base` 后缀。1.7B 来自 [Qwen 发布的固定版本](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e)。
复现时准备两个本地模型目录，包含配置、分词器和完整的 safetensors 权重。分片模型还需保留索引文件。

```bash
python -m scripts.compare_flink_sizes \
  --baseline /data/minillm-zhang/Qwen3-0.6B \
  --candidate /data/minillm-zhang/Qwen3-1.7B \
  --output outputs/flink-sizes-v1.json
```

脚本记录权重、配置、分词器、评测集和保留集摘要。两边都关闭思考模式，使用 CPU、8 线程，
每套题分别批量贪心生成最多 64 个新 token。独立专业题与应用题分别统计，通用完全匹配汇总三套题。
应用题源自项目的训练资料，本轮两个模型都未在项目中学习这些资料。无法核实模型预训练语料是否覆盖相同知识。

[原题报告](reports/flink-sizes-v1.json) 中多条长回答在结论前截断。另一次运行在上面命令中加 `--concise` 并更换输出路径，
对所有生成题统一加简答指令，详见[简答报告](reports/flink-sizes-concise-v1.json)的 prompt_prefix。
两次均用原始保留题计算回答损失。0.6B 与 1.7B 的六题测试损失分别为 6.585 和 11.584。

| 提示方式 | 模型 | 独立专业题 | 独立关键点 | 应用题 | 通用完全匹配 |
|---|---|---:|---:|---:|---:|
| 原题 | 0.6B | 1/20 | 10/42 | 1/20 | 5/13 |
| 原题 | 1.7B | 1/20 | 8/42 | 0/20 | 8/13 |
| 简答 | 0.6B | 1/20 | 9/42 | 1/20 | 4/13 |
| 简答 | 1.7B | 1/20 | 13/42 | 1/20 | 10/13 |

表格保留原规则分数。原题中 0.6B 在 wm-reassign 同时声称保留和覆盖旧值，仍被判通过。
1.7B 在 checkpoint-count 算出 2，因附带算式而未满足只写数字的要求。
简答时 1.7B 在 io-buffer 中写出了 120，却继续加 200 得出错误结果 320，关键词规则仍判通过。
该模型还在 wm-interval 写错方法名，在 io-repeat 误称重复完成会抛出异常。

两次 1.7B 的通用题完全匹配数均较高，专业题没有稳定优势。题量小、生成长度有限且规则可能误判，
本轮不能推断对两种模型做同数据微调后的差异，也不能单独确定模型容量是否为瓶颈。

### Qwen3-1.7B 与 0.6B 同数据微调对照

使用上节的本地 1.7B 模型，按 0.6B 历史实验的顺序重建两个训练文件。
脚本校验模型、数据和题集摘要，输出目录需为新路径。所有权重仅供实验，不登记或切换活动模型。

```bash
python -m scripts.finetune_flink_17b --base /data/minillm-zhang/Qwen3-1.7B --output outputs/flink-17b-v1
```

1. 用原始 25 条 SFT 训练问答微调一轮，每批 2 条，共 13 步。适配器保存在 initial 目录。
2. 重新加载初始适配器并重建 AdamW。420 条待审稿、原始 25 条和 13 条通用指令共 458 条，每批 8 条，训练一轮共 58 步。适配器保存在 incremental 目录。

两阶段都用种子 42、学习率 0.0001、LoRA rank 8 和 alpha 16，目标模块为 q_proj 和 v_proj。
脚本分别从磁盘加载两份适配器，按原题批量贪心解码，关闭思考模式，每题最多生成 64 个新 token。
对照数据来自 [0.6B 两阶段实验](reports/flink-420-pilot-v1.json)、[0.6B 应用题](reports/flink-applied-v1.json)
和[未微调的 1.7B](reports/flink-sizes-v1.json)。三套题各自判定质量门槛。

[1.7B 逐题结果与数据摘要](reports/flink-17b-v1.json) 对应单次 CPU 实验。两个阶段的输入文件分别与 0.6B 实验逐字节一致。
表中回答损失来自各 6 道验证题和测试题，专业题按原规则统计，通用完全匹配合计三套题。

| 模型与阶段 | 验证损失 | 测试损失 | 独立专业题 | 独立关键点 | 应用题 | 通用完全匹配 |
|---|---:|---:|---:|---:|---:|---:|
| 0.6B 初始 | 4.696 | 4.420 | 0/20 | 12/42 | 2/20 | 5/13 |
| 1.7B 初始 | 6.466 | 6.563 | 0/20 | 6/42 | 1/20 | 8/13 |
| 0.6B 增量 | 3.452 | 3.422 | 0/20 | 12/42 | 2/20 | 8/13 |
| 1.7B 增量 | 3.098 | 2.688 | 1/20 | 11/42 | 2/20 | 8/13 |

1.7B 初始模型在 rocks-factory 只提到共享设置和优先级，未说清谁优先，规则误判通过。
增量后通过的 wm-min、rocks-factory 和 checkpoint-summary 分别答对了水位线最小值、共享缓存优先级和统计重置。
但 wm-interval 仍把 setAutoWatermarkInterval 写成 setWatermarkInterval，io-repeat 误称重复完成会抛出异常。
同阶段 0.6B 答对的 cdc-progress，1.7B 将剩余块数误算成 49，正确答案是 27。

1.7B 增量后的保留题损失更低，但独立题只多通过一道，独立关键点少命中一个，三套题都未达标。
样本量、64 token 截断和关键词误判限制了结论。目前没有充分证据支持切换长期训练主模型。

### Qwen3 断点续训

以下命令用默认数据跑一轮 SFT，在第 5 步暂停，然后从同一目录继续到第 13 步。
启动时请选择全新的输出目录。需要 CPT 或 DPO 时，两条命令都加上对应的开关。

```bash
python scripts/train_qwen3.py --output outputs/flink-long --stop-after 5
python scripts/train_qwen3.py --output outputs/flink-long --resume
python scripts/evaluate_qwen3.py outputs/flink-long/best
```

- `--stop-after` 指跨阶段的全局步数。每组累积批次计一步，尾组单独更新。
  CPT 和 SFT 按有效 token 加权，DPO 按偏好对加权，沿用一轮、学习率 1e-5、beta 0.1。
- 在 `configs/training/qwen3.yaml` 设置 `gradient_accumulation_steps`、`max_grad_norm`、
  `warmup_steps` 和 `scheduler`（constant 或 cosine）。每阶段重建优化器并重新预热。
  使用单卡时设置顶层 `device: cuda`，可在 training 下选择 `precision: bf16` 或
  `fp16`，启用 `gradient_checkpointing: true` 节省显存。FP16 溢出跳过更新时日志标记 skipped。
- 每隔 `save_steps` 步、阶段结束或主动暂停时，原子替换 `latest.pt`。它包含可训练权重、
  AdamW 状态、混合精度缩放、PyTorch 随机状态、数据位置及 DPO 参考分数。
  意外中断后用 `--resume` 从最近断点重跑未保存的步，日志会回退到对应位置。
  首次保存前中断需换新目录重启。恢复会核对配置、阶段、基座名称或路径和数据摘要，
  请保持基座文件内容及运行环境一致。完成后可用新的输出目录和 `--model` 指向已有适配器开始新一轮。
- `train.jsonl` 记录损失、学习率、梯度范数等。每隔 `eval_steps` 步及各阶段末，
  在 SFT 验证集计算回答损失。训练完成后根目录导出最终模型，`best/` 导出所有阶段中
  验证损失最低的模型。`metrics.json` 的 after 指最终模型，best 字段给出最佳步数及损失。
  这些选项适用于训练脚本，简易 Trainer 接口保持原有行为。

### Qwen3 持续增量训练

从上一轮脚本导出的最终 LoRA 目录开始，每轮使用新的输出目录和新的优化器。
例如已有 `outputs/flink-v1`，把新增问答放入 `data/delta/sft/train.jsonl`
或 `data/delta/sft/train/*.jsonl`，使用与上一轮相同的 LoRA rank 和 alpha。

```bash
python scripts/train_qwen3.py --incremental-from outputs/flink-v1 --incoming data/delta --output outputs/flink-v2 --replay-ratio 0.25
```

- 可加 `--cpt`、`--dpo` 读取对应阶段的 train 文件或分片。只更新 CPT 或 DPO 时可以省略
  incoming 下的 sft 目录。没有新增样本的阶段会跳过，全部重复时命令报错退出。
- 使用最终适配器所在目录，需有 metrics.json。第一次更新读取上一轮训练语料和 SFT 保留集，
  请保留原文件。有 latest.pt 时会核对历史数据摘要。更早的实验没有断点时无法核实原文件是否变动。
  后续更新把 `--incremental-from` 改为上一轮输出目录。保留其 update 目录及基座模型。
- 每阶段按训练字段去除首尾空白后精确去重，忽略来源等元数据。相同问题的新答案会算作新样本，
  如需更正过时知识，请先检查历史回放中可能冲突的答案。SFT 和 DPO 的问题与保留集完全相同会被拒绝。
- 各阶段从历史唯一记录中按种子无放回抽样，回放数为新增数乘以 replay-ratio 后向上取整，
  最多取全部历史记录。默认 0.25，传 0 关闭回放。每轮在 update/history.sqlite 保存完整历史副本，
  需预留历史库、排序临时文件和混合训练集的磁盘空间。
- update/manifest.json 记录新增、重复和回放数量。中途暂停后用同一命令加 `--resume`，
  直接读取本轮快照。此后加入 incoming 的记录留待下一轮。可同时使用 torchrun 和 `--tensorboard`。
- metrics.json 的 retention 比较同一旧测试集更新前后的回答损失和完全匹配率，差值为更新后减更新前。
  损失上升或匹配率下降会设置 regression=true，仅供复核，不自动回滚。新知识掌握程度需另用独立题集评估。

### Qwen3 本地模型版本管理

注册完整训练目录中的最终 LoRA 适配器。已有训练结果用 register 登记，
新训练也可加 `--register 版本名` 在完成导出和评测后登记。登记不会自动切换当前版本。

```bash
python scripts/versions_qwen3.py register flink-v1 outputs/flink-v1
python scripts/versions_qwen3.py activate flink-v1
python scripts/train_qwen3.py --incremental-from @active --incoming data/delta --output outputs/flink-v2 --register flink-v2
python scripts/versions_qwen3.py list
python scripts/versions_qwen3.py compare flink-v1 flink-v2
python scripts/versions_qwen3.py best flink-v1 flink-v2
python scripts/versions_qwen3.py activate flink-v2
python scripts/infer_qwen3.py '如何配置检查点？' --model @active
python scripts/versions_qwen3.py rollback
python scripts/evaluate_qwen3.py @flink-v1
```

- 默认注册表为 `outputs/registry.sqlite`。管理命令可在子命令前传 `--registry 路径`，
  训练、推理和评测命令用同一选项。版本名和目录均不可重复，active 为保留名。
- list 展示当前版本、父适配器、基座、时间和指标。compare 按验证集回答损失从低到高排列，
  best 只推荐第一名，不改变当前版本。只比较基座标识、验证与测试题目及参考答案、生成长度一致的版本。
  指标取自各轮最终模型的 metrics.json。单轮训练中的 best/ 目录没有独立报告。
- 使用 `@版本名` 固定加载指定版本，`@active` 在命令启动时解析。长训练恢复时若当前版本已切换，
  请显式指定原版本。rollback 可连续退回之前激活的版本，已运行的进程不会热切换。
- 注册表记录绝对路径及适配器、分词器和评测文件摘要，不备份文件，也不校验外部基座权重。
  请保留原目录及基座。激活、回滚和通过别名加载时校验文件，校验失败不会切换当前版本。

### 一条命令运行 Qwen3 增量训练与评测

先用上节命令注册并激活一个完整 LoRA 版本，保留其训练数据。将审核导出的增量目录
作为输入，指定未注册的新版本名和不存在的输出目录。在仓库根目录用单进程运行。

```bash
python scripts/pipeline_qwen3.py flink-v2 --incoming outputs/flink-sft-delta --output outputs/cycles/flink-v2
```

默认只注册和评测。需要自动发布时在启动命令中加 `--activate-on-pass`。
同一次运行会固定启动时的 active 版本，复制配置和题集，创建数据快照，执行增量训练并注册候选，
随后与启动时的版本对照评测。激活前再次确认当前版本仍与基线一致，校验双方注册文件。
候选未达标或评测出错时，已注册的版本保留供复核。每轮使用新名称和输出路径。

- 默认使用 `configs/training/qwen3.yaml` 和 `configs/evaluation/flink_holdout_v1.yaml`，
  每题最多生成 64 个 token。可传 `--config`、`--suite`、`--max-new-tokens`、
  `--registry` 和 `--replay-ratio`。CPT 和 DPO 分别需加 `--cpt` 和 `--dpo`。
- 启用阶段的问答与本轮题集按归一化问题查重。带 status 字段的训练行须为 approved。
  未标状态的原有格式仍允许使用，因此请在导入前完成审核并检查来源文档和语义重合。
- 自动发布只看题集门槛。旧测试集的 retention 仅供复核。默认题集样本少，建议先校准门槛。
- 退出码 0 表示达标，1 表示未达标或未处理的运行错误，2 表示参数或校验错误。
  以输出目录的 pipeline.json 区分 passed、activated、rejected 和 failed，失败时查看 failed_stage。
  启动前校验失败可能不会创建目录。流水线不自动重试或续跑。
- incoming/ 是本轮输入快照，model/ 保存最终模型及 update/、metrics.json，
  benchmark.json 保存对照评测。请保留整个运行目录以便下一轮更新。

### Qwen3 专业能力评测与质量门槛

用相同题集和生成上限依次评测对照模型与候选模型。位置参数是候选模型，
`--baseline` 指定对照模型，两者均支持本地路径或注册表别名。

```bash
python scripts/benchmark_qwen3.py @flink-v2 --baseline @flink-v1 --output reports/v2-vs-v1.json --gate
```

默认使用 [Flink 示例题集](configs/evaluation/flink.yaml)，贪心生成最多 64 个新 token。
通过 `--suite` 替换 YAML 题集，`--max-new-tokens` 调整生成长度。
报告记录题集摘要、两组逐题输出、缺失关键点、命中风险词、指标变化和由通过转为失败的题号。
报告路径须为新文件。加 `--gate` 时未达标会在保存报告后返回退出码 1，
不加时只报告结果。默认不会切换版本，手动激活和回滚仍可独立使用。

如需通过评测后立即激活，请指定已注册的候选版本并以 `@active` 为对照。

```bash
python scripts/benchmark_qwen3.py @flink-v2 --baseline @active --output reports/v2-vs-active.json --activate-on-pass
```

`--activate-on-pass` 包含 `--gate` 的退出码行为。报告写入成功且达标后，
注册表会在同一事务内确认当前版本仍与评测基线一致，重新校验双方文件并切换版本。
校验失败时保留报告并退出，不执行切换。报告中的 `passed` 只表示评测结果。

| 指标 | 计算方式 |
|---|---|
| domain_pass | 专业题中命中所有关键点且没有风险词的比例 |
| domain_exact | 专业题与参考答案完全匹配的比例 |
| keypoint_recall | 命中关键点数除以全部专业题关键点数 |
| risk_rate | 专业题中出现任一指定风险词的比例 |
| general_exact | 通用题与参考答案完全匹配的比例 |

每题有唯一 id、group、prompt 和 expected。domain 题的 keypoints 每个子列表代表一个知识点，
命中其中任一表述即可。英文 API 区分大小写并匹配标识符边界。完全匹配前进行 NFKC 规范化并去掉首尾空白。
forbidden 仅用于标记已知错误说法，否定句或对比说明也可能触发。规则无法识别所有编造内容，
命中关键点也不保证整段回答正确，请复核逐题结果。

报告的 api_review 列出专业题中带括号、且参考答案未出现的疑似方法名，供人工复核，不影响评分。
[本地基座与现有 Flink 适配器的逐题对比](reports/qwen3-flink-benchmark.json) 中，适配器未通过示例门槛。

示例使用已有 6 道 Flink 测试题和 4 道简短通用题。默认要求专业题通过率至少 50%，
关键点召回率至少 60%，风险词命中率为零，通用题匹配率最多下降 10 个百分点。
这些阈值仅用于演示，题量不足以判断整体能力。用于发布决策前请另建未参与调参的独立题集并校准阈值。

### Flink 1.20 独立评测题集 v1

[独立题集](configs/evaluation/flink_holdout_v1.yaml) 包含异步 I/O 和水位线各 6 题，
另有 5 道通用题。每道专业题的 source 指向 `data/bigdata/raw/<source>.md`，
evidence 是文档原文。评测时只向模型提供 prompt。与旧示例共用两份测试文档，
问题独立，主题有重叠。请勿将题目、答案或来源文档加入训练。

```bash
python -m unittest discover -s tests -p test_flink_holdout.py
python scripts/benchmark_qwen3.py @flink-v2 --baseline @active --suite configs/evaluation/flink_holdout_v1.yaml --max-new-tokens 32 --output reports/v2-holdout.json
```

测试核对来源摘要、引文、文档分组和训练数据来源，并对照仓库中的 SFT、DPO、
候选表及旧评测题检查归一化重复。外部增量数据、语义改写及基座预训练数据不在检查范围内。
跨轮比较应固定题集摘要、生成上限和对照版本。题集或评分规则变动时另建版本。
样本量小，单道通用题就占 20 个百分点，沿用的示例门槛未经校准。
关键词评分不能可靠判断否定、方法顺序和因果关系，请复核逐题输出。

[首轮对照报告](reports/flink-holdout-v1.json) 使用 32 个新 token 上限。基座与现有 Flink LoRA
按规则均通过 0/12 道专业题，通用题均答对 3/5。关键点分别命中 5/28 和 4/28。
唯一差异在 io-recovery，基座的“记录历史数据”误中“记录”，两者均未答出恢复后重发请求。
部分回答截断，无法据此认定发生遗忘。后续可用新版本收紧评分规则并增加生成长度。

### Flink 小样本持续训练对照实验

使用上文从原始 data/bigdata 创建的完整快照。将 MODEL 改为本地 Qwen3-0.6B 基座路径，
输出目录须为新路径。

```bash
MODEL=/data/minillm-zhang/Qwen3-0.6B
python scripts/experiment_flink.py --model "$MODEL" --dataset outputs/datasets/flink-v1 --output outputs/flink-pilot
```

- 固定种子 42，使用 CPU 和简易 Trainer，每阶段训练一轮，重建 AdamW 优化器。
  LoRA 作用于 q_proj 和 v_proj，rank 8，alpha 16，学习率 0.0001。
- 从 679 条 CPT 训练文本随机取 16 条，再用原始 SFT 训练集前 15 条学习旧问答。
  从同一 SFT 权重分出两组。new 每步使用 2 条新问答，replay 每步额外混入 1 条随机抽取的旧问答。
  两组均按相同顺序学习余下 10 条新问答，各更新 5 步。回放组多处理 5 条样本，计算量不同。
- report.json 保存每阶段训练文件摘要、三组按回答 token 加权的损失和独立评测逐题输出。
  old、new 衡量对训练样本的拟合，test 是原始 6 道未训练问答。另用独立题集 v1
  批量贪心生成最多 32 个新 token。单次小样本结果不代表长期泛化能力。
- 每个阶段保存独立 LoRA 目录，供推理与复核。此脚本不执行模型注册、激活或断点恢复。

[Qwen3-0.6B 实测报告](reports/flink-pilot-v1.json) 中各阶段的回答损失如下，数值越低越好。

| 阶段 | 旧问答 | 新问答 | 保留测试集 | 专业关键点命中 |
|---|---:|---:|---:|---:|
| 基座 | 4.922 | 5.840 | 6.585 | 5/28 |
| CPT | 4.801 | 5.695 | 6.385 | 5/28 |
| CPT 后 SFT | 3.877 | 4.511 | 5.356 | 3/28 |
| 增量，无回放 | 3.383 | 3.531 | 4.534 | 4/28 |
| 增量，有回放 | 3.295 | 3.544 | 4.484 | 4/28 |

五次评测均通过 0/12 道专业题，通用题均为 3/5。两条增量分支的旧问答损失均下降，
本轮未观察到该指标上的遗忘。回放组旧问答和测试集损失略低，新问答损失略高。
两组逐题关键点判定一致。部分输出截断，例如 wm-interval 在写出方法名之前已用完生成额度。
本次结果不足以证明回放能改善专业问答或防止长期遗忘。

### 五轮 Flink 增量微调

使用原始快照和本地 Qwen3-0.6B 基座，以下输出目录需为新目录。

```bash
python -m scripts.continual_flink --model /data/minillm-zhang/Qwen3-0.6B --dataset outputs/datasets/flink-v1 --output outputs/flink-five
```

[五轮报告](reports/flink-five-v1.json) 使用种子 42 打乱 25 条 SFT 训练问答，每轮新增 5 条，
从第二轮起随机回放 1 条历史问答。各轮沿用同一 LoRA 权重并重建优化器，单轮训练一个 epoch。
输出包含每轮实际使用的 JSONL 和独立适配器，不会注册或激活模型。
first 固定为第一轮的 5 题，test 固定为原始 6 道保留题。new 和 old 随轮次变化，
分别指当轮新增题和此前所有训练题，损失均在当轮训练后计算。实验未设无回放对照。
独立生成沿用 holdout v1，基座和各轮均最多生成 64 token。基座与首轮的 wm-reassign
回答同时声称旧值保留和新值覆盖或替换，关键词规则误判为通过。

[补充题集](configs/evaluation/flink_extra_v1.yaml) 另含 8 道专业题和 3 道通用题，
未计入五轮报告。与 holdout v1 共用测试文档，可通过 benchmark_qwen3.py 的 --suite 单独运行。

### 从训练原文提取待审填空题

```bash
python -m scripts.generate_flink_qa outputs/flink-expanded-v1 --cloze-only --limit 2000 --exclude reports/flink-ai-review.tsv --output outputs/flink-cloze
python -m scripts.check_flink_qa check outputs/flink-expanded-v1 outputs/flink-cloze/review.tsv --output outputs/flink-cloze/check.json
```

该模式无需加载模型。它从符合筛选条件的训练段落中遮盖技术名称，排除部分上下文不完整的题目。
[生成统计](reports/flink-cloze-summary.json) 对应 567 个段落和 [183 条待审题](reports/flink-cloze-review.tsv)。
原文匹配不能保证答案唯一，审核时还需检查缺失的前提和代码片段。所有题目保持 pending，未参与训练。

### Qwen3 分片与流式读取

每个训练阶段可以单独选择原有的 `train.jsonl` 或 `train/` 目录。两者并存会报错。
例如将配置的 dataset 指向以下目录，训练命令保持不变。

```text
data/domain/
├── cpt/train/part-000.jsonl
├── cpt/train/part-001.jsonl
├── sft/train/part-000.jsonl
├── sft/train/part-001.jsonl
├── sft/validation.jsonl
├── sft/test.jsonl
└── dpo/train.jsonl
```

- 递归读取 train 下的 UTF-8 JSONL，忽略空行。CPT 使用 text，SFT 使用 prompt 和 response，
  DPO 使用 prompt、chosen 和 rejected。未启用的阶段无需准备文件。
- 默认按相对路径排序并保持行序。在 training 下设置 `shuffle_buffer: 8192` 后，
  每轮按 seed 和轮次打乱文件顺序，再在每个文件内分块打乱，每块最多 8192 条。
  缓冲区只保存偏移量和序号，设为 0 关闭打乱。恢复时保持相同设置。
- 每次启动或恢复时，主进程顺序扫描训练文件，计算 SHA-256 并在输出目录重建
  `cpt.idx`、`sft.idx` 或 `dpo.idx`。每条非空记录占 8 字节磁盘空间。
  建好索引后直接定位到恢复位置，按进程读取并解析样本。请使用可随机访问的普通文件，
  所有进程需共享数据和输出目录。训练运行期间不要修改分片。
- DPO 的固定参考分数仍在每个进程中按偏好对数量缓存，并写入断点。大规模 DPO
  需要额外预留内存和断点空间。验证集、测试集仍使用单文件。

### Qwen3 单机多卡 DDP

将训练配置的顶层 `device` 改为 `cuda`，使用支持 NCCL 的 PyTorch，每张 GPU 运行一个进程。
以下示例使用两张卡，先暂停再恢复。保留 `device: cpu` 可用 Gloo 做多进程检查。

```bash
torchrun --standalone --nproc-per-node=2 scripts/train_qwen3.py --cpt --dpo --output outputs/flink-ddp --stop-after 5
torchrun --standalone --nproc-per-node=2 scripts/train_qwen3.py --cpt --dpo --output outputs/flink-ddp --resume
```

- 每张卡保存完整模型副本。CPT 和 SFT 的全局批大小为进程数 × batch_size × gradient_accumulation_steps。
  DPO 每个进程每个微批处理一个偏好对。尾批保留所有样本，空闲进程以零权重参与同步。
- 各进程读取相同文件，分摊训练样本。仅主进程负责验证、写日志、保存断点和导出模型。
  断点包含各进程的随机状态，恢复时保持进程数、配置、数据和训练开关一致。

### TensorBoard 训练监控

在训练和恢复命令中添加 `--tensorboard`。单进程与 torchrun 使用相同开关，默认关闭。
安装可选依赖后，在仓库根目录启动训练。

```bash
python -m pip install -e '.[qwen3,monitor]'
python scripts/train_qwen3.py --output outputs/flink-monitored --tensorboard
```

另开终端执行 `tensorboard --logdir outputs/flink-monitored/tensorboard`，
浏览器打开 [本地面板](http://localhost:6006/)。将 logdir 改为 `outputs` 可比较多次实验。

- 主进程每 5 秒刷新一次事件文件，保存断点前也会刷新。横轴是全局步数。
  恢复时面板会隐藏断点之后的旧事件。已有训练可在恢复时首次打开监控，历史步数不会补录。
- CPT、SFT、DPO 分别记录损失。train 下记录学习率、裁剪前梯度范数和跳过更新标记。
  validation/answer_loss 使用 SFT 验证集，按配置的验证频率更新。
- speed 下记录全局每秒样本数，以及 CPT/SFT 有效目标 token 或 DPO 偏好对的每秒处理量。
  单步计时不含验证和保存。stage_eta_seconds 根据本次启动后当前阶段的平均耗时估算剩余秒数，
  不含后续阶段。CUDA 额外记录主进程每步 PyTorch 分配的显存峰值，单位为 MiB。

## 批量推理与 LLMEngine

```python
from minillm import LLM, SamplingParams

llm = LLM("outputs/qwen3-bigdata", max_num_seqs=8,
          max_num_batched_tokens=512, num_blocks=128, block_size=16,
          enable_prefix_caching=True)
params = SamplingParams(max_tokens=64, temperature=0.7, top_k=40,
                        top_p=0.9, repetition_penalty=1.1, seed=42)
outputs = llm.generate(["介绍 Flink", "介绍 Kafka"], params)
for output in outputs:
    print(output.request_id, output.text, output.finish_reason)
```

单个字符串仍返回字符串，字符串列表返回按输入顺序排列的 RequestOutput 列表。
stream 逐段返回文本。max_new_tokens 是 max_tokens 的兼容别名。
temperature=0 使用贪心解码。重复、频率和存在惩罚计入提示和已生成的 token。
同一请求的随机生成器随请求保存，seed 不依赖批次顺序。

需要动态加入、抢占或取消请求时，直接逐步驱动单线程引擎。

```python
from minillm import LLMEngine, SamplingParams

engine = LLMEngine("outputs/my-model", max_num_seqs=4, max_num_batched_tokens=64)
engine.add_request("a", "Flink", SamplingParams(max_tokens=32))
engine.add_request("b", "Kafka", SamplingParams(max_tokens=16))
while engine.has_unfinished_requests():
    for result in engine.step():
        if result.finished:
            print(result.request_id, result.text, result.finish_reason)
```

- step 返回该步有输出的请求，text 和 token_ids 是累计结果。分块预填充期间可能返回空列表。
  stop 表示遇到结束符，length 表示达到生成或上下文上限。
- FCFS 准入，按步轮转。每步消耗不超过 max_num_batched_tokens 个输入 token。
  相同本步输入宽度的请求合批，历史长度可以不同。已完成请求释放空间后下一步补位。
- abort_request(id) 移除等待或运行中的请求。preempt_request(id) 把运行请求退回等待队尾，
  重新准入时恢复生成历史并重算缺少的 KV。容量不足时默认排队，不自动抢占。
- 首次缓存推理分配固定 KV 池。默认至多约 4096 个槽，按块向上取整。
  单个请求按提示长度加最大生成长度减一预留槽位，超出池容量会报错。
  可用 num_blocks × block_size 调整容量。关闭缓存时完整序列要能放入单步预算。
- KV 池字节数为 2 × 层数 × 槽数 × KV 头数 × 头维度 × 每元素字节数。
  开启前缀复用后，已释放请求的完整提示块按 LRU 淘汰，保留最后一个提示 token 重算。
  在途请求独占块。注意力计算前按页表收集稠密张量，尚无融合的 PagedAttention GPU 内核。
- 自研模型、旧模型和 Qwen3 共用调度器、采样器和缓存池。Qwen3 通过 Transformers Cache
  接口向池写入各层 K/V，仍使用原模型的注意力算子。

运行以下 CPU 示例可比较全量重算、KV 缓存与前缀复用，检查逐 token 结果是否一致。
输出的池大小不包含模型权重和临时张量。短测吞吐量受硬件、线程数及输入长度影响。

```bash
python examples/benchmark_engine.py outputs/qwen3-bigdata --tokens 8 --threads 6
python examples/benchmark_engine.py outputs/my-model
```

## MiniVideo 运动生成实验

在仓库根目录运行。只依赖 PyTorch，无需下载数据或权重。

```bash
python -m minivideo.demo
python -m minivideo.demo --sample-only
```

第一条命令在 CPU 上训练 1000 步，覆盖 `outputs/minivideo/model.pt`，
然后重新加载权重并生成 [动画预览](outputs/minivideo/preview.html)（本地浏览器打开）。
第二条命令只加载已有权重并重新采样。用 `--output` 指定独立实验目录，
用 `--steps` 修改训练步数。

训练集只有两条 4 帧、8×8 灰度视频，类别 0 表示向右，1 表示向左。
模型按帧切分空间块，对所有时空位置做联合注意力，用时间步和类别调制各层。
Flow Matching 在噪声和视频之间线性插值，回归视频减噪声的速度。
采样从高斯噪声出发，执行 32 步欧拉积分。

评估用 32 组新噪声，每组分别生成两个方向。clipped_mse 是输出截断到
[-1, 1] 后的像素均方误差。exact_clips 统计以 0 为阈值二值化后，
所有帧的每个像素都与目标一致的片段数。该实验验证训练和采样流程，
只测试对两条模板的记忆，尚未接入自然语言、真实视频或 Wan 权重。

### 中文文本控制运动

```bash
python -m minivideo.demo --text
python -m minivideo.demo --text --sample-only
```

默认权重与动画保存在 `outputs/minivideo-text/`。训练使用四种句式、两个方向，
共八条描述。验证使用未参与训练的“白色小方块往右滑行”和“白色小方块往左滑行”。
视频目标仍为上面的两条模板。实验只验证有限词表内的方向控制。

`VideoDiT(classes=None)` 使用字符级 Transformer 编码提示词，各层以视频块为
查询、文本为键和值做交叉注意力。编码器和视频模型联合训练。自定义提示词
限于 `minivideo/text.py` 中的字符，最长 32 字。训练后可这样采样：

```python
import torch
from minivideo import VideoDiT, sample
from minivideo.text import tokenize

model = VideoDiT(classes=None)
model.load_state_dict(torch.load("outputs/minivideo-text/model.pt", weights_only=True))
ids = tokenize(["向左移动", "向右移动"])
noise = torch.randn(1, *model.shape).repeat(2, 1, 1, 1, 1)
clips = sample(model.eval(), noise, ids).clamp(-1, 1)
```

### 3D RoPE 运动实验

```bash
python -m minivideo.demo --text --rope
python -m minivideo.demo --text --rope --sample-only
```

`VideoDiT(classes=None, rope=True)` 保留可学习的绝对位置向量，
在每层视频自注意力中按帧、块行、块列分别旋转 Q 和 K。V 和文本交叉注意力
保持原样。各层共享旋转表，加载模型时按固定视频形状重新构建。
每头维度必须为不小于 6 的偶数。默认每头 16 维，时间、行、列分别占 8、4、4 维。

文本实验的权重及动画保存在 `outputs/minivideo-text-rope/`。
去掉 `--text` 可运行类别条件实验，输出到 `outputs/minivideo-rope/`。
采样时使用与训练相同的选项。旧权重继续使用原命令，省略 `--rope`。

### Video VAE 与潜空间训练

```bash
python -m minivideo.demo --text --rope --latent
python -m minivideo.demo --text --rope --latent --sample-only
```

默认输出目录为 `outputs/minivideo-text-rope-latent/`。请一起保存
`vae.pt`（编解码器、潜变量均值和标准差）与 `model.pt`（DiT）。
省略 `--latent` 仍在像素空间运行。

1. 用 `--vae-steps`（默认 500）控制 VAE 训练步数。非因果 3D 卷积将时间、
   高度、宽度各减半，三个维度均要求正偶数。单条样本从
   `[1,4,8,8]` 变为 `[2,2,4,4]`，元素数降到四分之一。
   训练时从对角高斯分布重参数化采样，损失为重建 MSE 加 0.001 倍平均 KL。
   针对方块仅占 1/16 画面的问题，演示将前景误差乘 15，背景权重为 1。
   日志中的 vae_mse 使用后验均值重建，按原始像素等权计算。
2. 固定 VAE，标准化两个样本的后验均值，使用 2×2 空间块训练 DiT
   （默认 1000 步，可用 `--steps` 调整）。
3. 从高斯噪声生成潜变量，反标准化并解码，按原像素空间指标评估。
   两条视频同时用于训练和重建评估，保留句式只检验文字方向控制。

### MP4 数据与特征缓存

安装 `python -m pip install -e '.[video]'`。UTF-8 JSONL 每行例如
`{"video":"clips/001.mp4","caption":"机械臂向右移动"}`，相对路径以清单所在目录为准。
`minivideo.data.VideoDataset` 从首帧按时间戳取样，每个采样点取首个达到该时间的帧，
居中裁剪后缩放，返回 [-1,1] 的 RGB 张量 [C,T,H,W] 和描述。过短片段报错。
`cache_pairs` 接受两个批量编码函数，将视频和文字特征逐条存到新目录。
`CachedPairs` 按模型标识检查并按需读取。更换数据、尺寸或权重后请重建缓存。

### Wan 2.1 文生视频

安装 `python -m pip install -e '.[wan]'`，准备本地 Diffusers 格式
Wan2.1-T2V-1.3B 模型目录（下例为 /models/wan）。程序只读取本地权重。
默认 256×256、17 帧、8 fps。宽高须为 16 的倍数，帧数为 4k+1。
自动选择 CUDA 或 CPU，支持 BF16 的 CUDA 使用 BF16，VAE 始终使用 FP32。

```bash
python -m minivideo.wan /models/wan outputs/base.mp4 --prompt '机械臂向右移动'
python -m minivideo.wan /models/wan outputs/wan-cache --manifest data/train.jsonl
```

缓存阶段省略 DiT，保存 Wan VAE 按通道标准化的后验均值及 512 位置的文本特征。
生成和缓存请使用相同尺寸、帧数和帧率。缓存目录必须为新路径。

### Wan LoRA 训练与回放

完成上面的缓存后使用同一基座。以下为单设备实验起点，输出目录须为新路径。

```bash
python -m minivideo.wan_lora /models/wan outputs/wan-cache outputs/wan-adapter --rank 8 --steps 100 --lr 1e-4
python -m minivideo.wan /models/wan outputs/tuned.mp4 --prompt '机械臂向右移动' --adapter outputs/wan-adapter
```

训练只加载 Transformer，对自注意力和交叉注意力的 Q/K/V 与输出投影加入 PEFT LoRA。
默认 batch size 为 1，均匀采样 1 到 1000 的时间步，预测噪声减去干净潜变量。
推理适配器与续训状态分开保存。推理在内存中合并适配器，使用同一提示词、
尺寸和种子（默认 42）对照 base.mp4 与 tuned.mp4。请另用未参与训练的描述
和素材评估运动方向、动作顺序、主体一致性以及画面闪烁。

离线验证命令为 `OMP_NUM_THREADS=1 python -m unittest discover -s tests`。
Wan 测试使用随机初始化的小模型，检查张量、编码解码和权重回载。
未安装可选依赖时相关测试跳过。完整基座需要另备权重、算力和有训练授权的素材。

### Wan 长期训练

安装 `python -m pip install -e '.[wan]'`。先确认目标机器的
`python -c "import torch; print(torch.cuda.is_available())"` 输出 True。
建议先用少量已授权素材跑 10 步，检查显存、验证视频、指标和恢复，再扩大数据量。
以下示例沿用上方缓存，训练 300 次优化器更新。

```bash
python -m minivideo.wan_lora /models/wan outputs/wan-cache outputs/run01 \
  --steps 300 --rank 8 --lr 1e-4 --batch-size 1 --accumulation 4 \
  --gradient-checkpointing --save-every 25 --tensorboard \
  --validation-every 100 --validation-prompt '固定机位，机械臂向右移动' \
  --height 256 --width 256 --validation-steps 20

tensorboard --logdir outputs/run01/events
```

- 有效批量为单进程 batch size × 累积次数 × 进程数。每次从同一形状桶内有放回抽样，小数据集可能重复。每个进程按种子、步数和进程号重建抽样与噪声。
- 新实验使用新目录。每次保存都会更新可直接传给 `--adapter` 的 PEFT 文件，并原子替换最新续训文件 `latest.pt`（可训练权重、AdamW 状态、步数和配置）。仅保留最近一个断点。首次保存前中断需另开新目录。
- 中断后重复原命令并追加 `--resume`。步数表示目标总步数。常数学习率允许增加总步数，余弦调度需保持原总步数。保留相同基座、缓存、训练参数、验证提示词和进程数。请勿原地改写权重或缓存。恢复时清除断点之后的旧指标。
- `config.json` 记录训练参数，`metrics.jsonl` 逐步记录损失、学习率、梯度范数、训练耗时和 CUDA 峰值分配显存（如可用）。TensorBoard 可选。
- 主进程在验证前保存断点，固定种子生成 `sample-*.mp4`。验证复用训练中的 Transformer，并额外加载文本编码器和 VAE，可能显著增加显存和耗时。显存有限时省略验证参数，使用独立推理命令回放。旧缓存缺少帧数和帧率时默认 17 帧、8 fps。

#### 数据与调度选项

新缓存可以按原视频宽高比选择最接近的尺寸，中心裁剪后缩放。每个桶按高×宽指定，边长为 16 的倍数。

```bash
python -m minivideo.wan /models/wan outputs/cache02 --manifest data/train.jsonl \
  --bucket 256x256 --bucket 256x448 --bucket 448x256 --frames 17 --fps 8
```

- `--warmup 20 --schedule cosine` 线性预热后余弦衰减。默认无预热，学习率恒定。
- `--sampling logit-normal` 以标准正态变量的 sigmoid 采样噪声比例，默认均匀采样。
- `--caption-dropout 0.1` 以 10% 概率换用空提示词编码。`--quality-weighted` 按清单中的正数 `quality_score` 比例采样，缺省权重为 1。两项均需新版缓存。
- 验证分辨率通过训练命令的 `--height` 和 `--width` 单独设置。

#### 分布式和实验性偏好训练

单机双卡可将训练命令开头替换为
`python -m torch.distributed.run --standalone --nproc-per-node=2 -m minivideo.wan_lora`。
使用 Accelerate 管理进程设备，PyTorch DDP 同步梯度，每张卡持有完整模型。未实现 FSDP 分片。

偏好训练需为每条描述提供优选和劣选视频，再重新缓存。例如

```json
{"video":"good.mp4","rejected_video":"bad.mp4","caption":"机械臂向右移动","quality_score":0.9}
```

在训练命令中加 `--preference-beta 10` 可试运行配对损失。优劣样本共享时间步、噪声和描述，以关闭 LoRA 的基座为参照，优化优选样本相对劣选样本的流匹配误差改善幅度。该选项替换普通流匹配损失，默认 0 关闭。每批会同时处理两组视频并额外执行参考前向，需单独测量显存。该实现从基座初始化新 LoRA，尚未支持从另一份 SFT 适配器开始偏好训练。

### 从原始视频到第一次 GPU 训练

准备 UTF-8 的 `data/raw.jsonl`，每行一个有训练授权的原始文件。路径相对清单所在目录。相同拍摄来源或同一长视频的不同文件请填相同的 `source_id`，避免跨集合泄漏。

```json
{"video":"raw/arm01.mp4","source_id":"camera01-day1","caption":"固定镜头下机械臂向右移动","quality_score":0.9}
{"video":"raw/arm02.mp4","source_id":"camera02-day2","caption":"机械臂将零件放入料箱"}
```

```bash
python -m pip install -e '.[wan]'
python -m minivideo.preprocess data/raw.jsonl outputs/dataset-v1 \
  --frames 17 --fps 8 --val-fraction 0.1
```

- 生成 `train.jsonl`、`val.jsonl`、`audit.jsonl` 和 `summary.json`。每个片段用原文件和起始秒数定位，不转码。请保留原文件与清单的相对位置。只有一个有效来源时保留全部训练样本，验证集为空。输出目录须为新路径。
- 预处理逐帧比较缩略图 RGB 平均绝对差，默认达到 60 时切镜，可用 `--cut` 调整。每个镜头抽取完整窗口，尾部不足一段的帧舍弃。量化缩略图序列指纹相同的只保留首次出现者，无法保证识别所有相似片段。
- 查看审计记录中的 `motion`（灰度帧差）和 `sharpness`（拉普拉斯方差）分布后再设置 `--min-motion` 和 `--min-sharpness`，默认阈值均为零。`review_watermark` 标记固定角落边缘供人工复核，不能确认水印。质量采样权重沿用原始清单。
- 默认复用原视频描述，长视频包含多个动作时请逐段校对。可用 `--captioner /path/to/executable` 指定可信的本地标注程序。每段依次传入原视频绝对路径、起始秒、帧数和 fps，读取标准输出中的描述，超时 300 秒。仓库未内置视频理解权重。

检查清单后在 CUDA 主机执行以下命令。先确保 PyTorch 能识别 GPU，基座为本地 Diffusers 格式。

```bash
python scripts/wan_smoke.py /models/wan outputs/dataset-v1 outputs/smoke-v1 \
  --prompt '固定机位下机械臂向右移动'
```

脚本默认取训练集前 16 段（可用 `--limit` 调整），以 256×256 缓存，训练 5 步后重启进程恢复至第 10 步，检查步数连续性，再以相同种子生成 `base.mp4` 和 `tuned.mp4`。`report.json` 记录设备和训练峰值显存。该试跑用于验证训练流程，10 步的输出无法证明泛化效果。仅在测试微型模型时使用 `--allow-cpu --size 32`。正式训练可将预处理生成的 `train.jsonl` 直接传给缓存命令，保持帧数和 fps 一致。
