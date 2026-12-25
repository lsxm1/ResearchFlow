# 单跳事实题的检索与决策对照

2026 年 12 月 24 日复核　12 题　deepseek-chat

研究问题是当原文已有可直接核对的型号或数字时，多步决策能否提高命中率。基线一次混合检索后调用模型，Agent 使用相同检索器，按工具返回决定是否继续。两组使用同一判分函数。

| 组 | 命中 | 平均步数 / 调用 | 平均耗时 |
|---|---|---|---|
| 基线（混合检索一次 + 同模型） | **12 / 12** | 1 | 1.7 s |
| Agent（模型选工具） | **12 / 12** | 2.1（11 题 2 步、1 题 3 步） | 5.0 s |

**主要发现。** 两组均完整命中这 12 道题，基线平均耗时较短。模型能否补齐缺失字段可进一步查看[复杂任务对照](实验_复杂任务Agent对照.md)。

## 对照条件

- 按 arXiv 编号和版本选择文献，避免 BERT、ALBERT 与 RoBERTa 的名称造成混淆。
- 对数字按量级归一，检查否定语境。65M 与 65 million 等值，65 billion 不等值。
- 明确 Longformer 题目对应的模型设置。基线与 Agent 都启用相同的混合检索器。
- 基线首次运行 T1 时发生接口异常，原轮为 11/12。表中列出重跑结果。早期纯 BM25 基线与旧判分记录仅供开发追溯。

## 语义后端复查

在本组题上，BGE 和 LSA 都达到 12/12，平均耗时分别为 5.0 秒和 6.1 秒。单组耗时包含模型请求及部分索引准备开销，不能直接推断普遍速度差异。

## 重跑

准备好[测试语料](部署指南.md)与模型后分别执行。需要保留两组文件时为每组指定不同输出路径。

~~~bash
python scripts/evaluate_agent_value.py --mode baseline --out scripts/.cache/agent_value_v2_baseline.json
python scripts/evaluate_agent_value.py --mode agent --out scripts/.cache/agent_value_v2_agent.json
~~~

脚本和历史版本见 [cb42af1 记录](https://github.com/lsxm1/ResearchFlow/blob/cb42af1/docs/实验_Agent价值对照.md)。
