# Flink 1.20 试验语料

除下述独立连接器目录外，raw 保存 Apache Flink release-1.20.0 的原始文档。基础版 11 份文档的来源链接和 SHA-256 见
[manifest.json](manifest.json)。原文版权归 Apache Software Foundation 及其贡献者所有，
沿用 [Apache License 2.0](../../LICENSE)，附上游 [NOTICE](NOTICE)。

CPT 文件为修改过的派生文本，去除了页头、注释、代码块和部分标记，按行筛选 25 至 400 字符
的文本，再按 NFKC、大小写和标点归一化去重。保留部分英文和 API 名称。
每行单独作为一条训练样本，片段可能缺少上下文，不保证句子完整。

questions.tsv 是围绕这些文档编写的中文问答，未经领域专家复核。DPO 的 6 条偏好对
使用训练集回答和人工构造的错误答案，不代表线上用户反馈。错误答案仅用于偏好训练。

| 分组 | 主题 | CPT 片段 | SFT 问答 |
|---|---|---:|---:|
| 训练 | 检查点、状态、状态后端、窗口、处理函数、基础算子 | 679 | 25 |
| 验证 | 执行模式、保存点 | 113 | 6 |
| 测试 | 异步 I/O、水位线 | 127 | 6 |

按源文档分组，两个任务沿用同一划分。问答检查空值和重复问题。
跨文档可能提及相同概念，尚未执行语义去重，也无法排除基座预训练时已接触上游文档。
训练时指定 train.jsonl，避免递归读取同级保留集。

## 扩展版

[扩展清单](../../configs/data/flink-expanded.yaml) 另收录 35 份同一上游版本的原文和 SHA-256，
位于 raw 下的 concepts、dev、learn-flink、ops 子目录，保留上游相对路径和文件内容。
涵盖集群架构、DataStream、Table API、SQL 查询、故障恢复和性能调优。沿用上述许可证和 NOTICE。
构建段落时移除 HTML 表格和围栏代码，保留行内代码中的星号，按归一化段落去重。
此版本与基础版共用保留文档，跨文档可能包含相近知识。

[新增候选问答](expanded.tsv) 共 24 条，依据清洗后训练段落编写，未经过专家审核。
请使用[合并审核流程](../../README.md#flink-扩展语料与合并审核)，不要直接拼入训练集。


## 连接器增量语料

raw/connectors 下的 debezium.md、parquet.md 来自 Apache Flink release-1.20.0，
kafka.md 来自 Apache Flink Kafka Connector v3.3.0，附[连接器上游声明](raw/connectors/NOTICE)。
原文保留 Apache License 2.0 许可及文件头，[清单](../../configs/data/flink-connectors.yaml) 记录 URL 和原始文件 SHA-256。
connectors.tsv 的引文来自清洗后的段落，问题和回答按相应版本的文档编写。
