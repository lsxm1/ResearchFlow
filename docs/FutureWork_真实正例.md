# Future Work 真实正例：词面判据判 solved 的 3 条，逐条过模型复核

**日期**：2026-12-24　**素材**：data_test 全库 22 篇（不含 541 页教材）的真实引用关系
**脚本**：`scripts/check_future_work_positive.py` + 本节记录的模型判定调用

## 背景

第二轮复审指出：全库 40 条方向全部 `unchecked`，功能看起来"没在用"。
解决办法不是降低门槛凑数，而是把**词面判据已经判成 `solved` 的真实条目**拿出来逐条质询模型
——同样一个问题："后继论文真的把这条方向做掉了吗？"

## 结果：3 条词面 solved，模型只认可 1 条

| # | 提出方向（论文） | 词面判据给的"成果句"（后继论文） | 模型判定 | 说明 |
|---|---|---|---|---|
| 1 | Longformer p1："Transformer 模型无法处理长序列，因为自注意力是二次复杂度" | Fastformer p9："我们提出 Fastformer，基于加性注意力，能以线性复杂度高效处理长序列" | ⚠️ 先判 true 后**线上复核改判 false**（加性注意力 ≠ 滑动窗口注意力，机制不同） | 仅"同主题、同目标"不构成"实现了指定方法" |
| 2 | BERT p1："现有技术限制了预训练表示的能力——标准语言模型是单向的，限制预训练架构选择" | GPT-3 p7："fine-tuning 是传统方法，zero/one/few-shot 只需前向…" | ❌ match=false, high | 成果句讲的是 few-shot，不涉及"单向性"或"双向预训练" |
| 3 | Transformer p6："为提升长序列性能，自注意力可限制在邻域 r 内" | Longformer p5："Training … 希望用 GPU 能容纳的最大 window 和序列长度训练" | ❌ match=false, high | 成果句讲的是训练显存，不是"把注意力限制到邻域" |

## 结论（必须写得难看才诚实）

- **词面判据的 3 条 solved 里有 2 条是假阳性**（模型高置信度否定）。这正是复审要求"不要降低门槛"的原因：
  按词面判据看起来有 3 个正例，逐条质询后只有 1 个站得住。
- **真实正例是 1 号**：Longformer（2020-04）提出的"长序列二次复杂度"问题，被 Fastformer（2021-08）
  以线性复杂度加性注意力解决；系统用共享短语 `long sequences` + 3 个实词判出，证据句页码与原文可核对。
- 要扩大真实正例，需要往库里加更多"后继论文"（例如 Longformer 的 LED 被后续工作解决的条目），
  而不是放宽判定。当前 22 篇只有 3 条词面命中，这是**样本限制，不是机制失灵**——机制在受控用例
  `scripts/demo_future_work.py` 与这条 1 号里都验证过。

## 第三轮复审后的处理（12-24 晚）

第三轮复审指出：BERT→GPT-3 这条假阳性在 22 篇报告里已被自行否定，但线上（23 篇含教材）仍以「已被解决」展示。
处理方式不是删数据，而是把复核前移：

1. **词面判 solved 的候选也必须过模型二判**（`_check_pair_model`，`confidence=high` 才采信）——不再只在"词面没命中"时才调模型；
2. 高置信度否决 → 降级为 `unchecked`，并保留 `model_rejected` 记录（含模型理由）；
3. 未经复核（预算用尽/离线）→ 标 `words-unverified`「候选回应」，不再显示为「已被解决」；
4. 前端把三层分开显示：**已被解决（模型复核）/ 候选回应（未复核）/ 复核否决**。

实测（23 篇库，清缓存后重跑）：`solved` 2 → **1**（Longformer→Fastformer 当时被模型复核通过），
BERT→GPT-3 被否决 → 39 unchecked、`by_model: 1`。

## 第四轮复审后的改判（12-24 深夜，线上实测）

第四轮复核对 23 篇库重跑 Future Work（模型+词面），Longformer→Fastformer 也被模型以高置信度否决：
"Fastformer 用的是加性注意力（additive attention），Longformer 问的是滑动窗口/局部注意力，机制不同"。
线上最终 **54 条自述 → 48 条聚类 → 展示 40 条，0 solved / 0 partial / 0 open / 40 unchecked**，
两条 `model_rejected`（BERT→GPT-3、Longformer→Fastformer）都带模型理由展示。

因此本文件第 1 节的"真实正例"只在**词面判据 + 当时口径**下成立，已被更严的复核口径否决。
现在的口径是：**区分「后续研究回应了同一个问题」与「后续研究实现了指定方法」**——
只有后者才算已被解决；主题相邻、目标相同但机制不同的，不算。0 solved 不是缺陷：
库里本来就没有"后继把这条方向原样做掉"的硬证据，严谨的否决过程本身就是可展示的创新。

## 复现

```bash
# 1) 导出词面判据下 solved 的条目（脚本在 scripts/ 里，产物 /tmp/fw_solved_word.json）
# 2) 逐条调模型：match / confidence / why
#    见 /tmp/ask_fw_model.py 的 prompt（与 future_work._ask_model 同口径）
```
