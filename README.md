# ResearchFlow · 科研证据工作台

**在线演示**：<https://researchflow-reader.app.workbuddy.host/?sharecode=EJABCGDLWS>
（预置 22 篇 Transformer 领域论文，可直接检索、对比、看图谱；无需注册）

**源码仓库**：<https://github.com/lsxm1/ResearchFlow>
（公开仓库，含省赛到国赛的完整提交历史；`main` 为当前开发线，运行方式见下文「快速开始」）

一个把「模型不可信」当作前提来设计的文献阅读系统：**每条结论都能回到原文的具体页、块和坐标；模型答错时系统拒答，而不是圆场。**

面向传智杯「AI 大模型创新应用挑战赛」。参赛者：西安交通大学 李旭（研究生组）。

---

## 它解决什么

读论文时真正费时间的不是"读"，是**核对**：这句话到底出自哪一篇、哪一个实验设置、哪一个数字。

所以这套系统的重点不在"用大模型回答问题"，而在**答案必须可核验**：

- 检索到的每一段都带 `document_id + page + block + bbox`，点一下跳到原文对应位置并高亮；
- 模型生成的每条结论都要过一遍**代码写的裁判**——数字必须出现在它引用的段落里，否则该条结论被移除，只留原文候选；
- 检索不到就明说检索不到，不用常识补全。

裁判是确定性的代码，不是"让模型自查"。这条是整套设计的支点。

---

## 核心能力

| 模块 | 能力 | 可核对的数字 |
|---|---|---|
| **细粒度解析** | 双栏/单栏/扫描件/长文档；标题树、表格、图表、参考文献 | 扫描件 15 页全识别（`scan_pages=0`）；541 页解析 24.9s、内存 +8MB |
| **语义去重与版本演进** | 按正文指纹判重；同一篇的不同版本合并为一个节点 | v1 vs v7 逐句对齐：112 处实质修订、57 增、30 删 |
| **抗幻觉问答** | BM25(Sparse) + 128 维 LSA(Dense) 双路召回，RRF 融合；claim 逐条回原文核验 | 官方用例回归 11/11 通过 |
| **跨文献对比** | 按字段成表，缺项标"未找到"而不是编；训练硬件/步数支持表格单元格级定位 | 多篇对比产出结构化表格 + 每格出处 |
| **引用图谱** | 四种中心性互证判"基石"；Future Work 跨论文跨版本去重 + 时间线排除已解决 | 22 篇 → 20 节点、64 条边、8 基石 |
| **写作辅助** | 提纲 + TikZ/Graphviz/Mermaid 拓扑图脚本；CSV → 表格/柱线/雷达图 + 图注 | — |

### 两个诚实的设计选择

**Dense 用的是 LSA，不是 embedding 模型。** 128 维 TF-IDF + 截断 SVD，本地计算，不依赖任何模型下载。理由是科研场景常在断网环境，也不想让"能不能检索"取决于能不能拉到 300MB 权重。代价是语义质量不如 bge 这类模型——这一点写在 `vectors.py` 的注释里，不含糊。

**公式只做定位与原文保全，不做 LaTeX 还原。** 原生 PDF 的公式块能识别、能定位、原文能取；扫描件的公式不做 OCR 猜测。与其把猜错的符号写进证据链，不如标注位置、保留原文。

---

## 技术架构

```
前端  React + TypeScript + Vite        PDF 阅读、联动翻译、对比表、图谱
后端  Python + FastAPI + SQLite        解析、检索、任务执行、证据核验
解析  PyMuPDF（文本/表格/坐标）+ Tesseract（英文 OCR）
模型  任意 OpenAI 兼容服务（默认关闭，关闭时走确定性证据模式）
```

三个关键机制：

1. **决策循环**（`loop.py`）：模型每步输出 `{action, args}`，代码执行工具并把结果回灌，再由模型决定下一步。`MAX_STEPS=6`、`MAX_SECONDS=90`，超限标 `budget_exhausted` 而不是假装没找到。轨迹里的"为什么走这一步"由代码比对前后工具返回推导，不取模型自述。
2. **裁判**（`guardrails.py`）：三级——证据注入打标但不删证据、越权动作执行前拦下、诚信边界只提示不拒答。兜底合成的答案同样要过裁判，兜底不能伪造成功。
3. **写锁**（`db.py` → `write_guard`）：SQLite 在 WAL 下多写者会撞；删文献不删文件之类的泄漏也在这里收口。

---

## 快速开始

**要求**：Python 3.11+、Node.js 20+。

```bash
pip install -r backend/requirements-lock.txt
cd frontend && npm ci && npm run build && cd ..
cp .env.example .env          # 填模型服务；不填则走证据模式
python run_server.py          # 读 $PORT，默认 8000
```

浏览器打开 <http://127.0.0.1:8000>。

Docker：

```bash
docker compose up --build
```

### 配置模型

```ini
RF_MODEL_MODE=openai_compatible
RF_MODEL_BASE_URL=https://api.deepseek.com/v1
RF_MODEL_NAME=deepseek-chat
RF_MODEL_API_KEY=sk-...
```

不配置也能用：解析、检索、图谱、对比表、引用跳转全部可用，只是答案来自确定性流水线而非模型。**真实 `.env` 不要提交**，仓库里只有 `.env.example`。

---

## 验证

```bash
# 后端回归（301 项，约 14 秒）
python -m unittest discover -s backend/tests -p "test_*.py"

# 代码规范
ruff check backend scripts

# 官方测试用例 3.1/3.2/3.3 一键回归（默认不调模型）
RF_DATA_DIR=data_test python scripts/run_acceptance.py
RF_DATA_DIR=data_test python scripts/run_acceptance.py --with-model

# 图谱指标的外部效度检验（与 OpenAlex 全局被引的秩相关）
RF_DATA_DIR=data_test python scripts/evaluate_graph_metrics.py
```

当前状态：**301 项通过（6 skip）**、ruff 全绿、官方用例 11/11。

### 实验记录

- [`docs/实验_图谱指标外部效度.md`](docs/实验_图谱指标外部效度.md)：库内中心性能否反映学术界真实地位。结果 ρ(入度)=0.457、ρ(PageRank)=0.454、ρ(介数)=0.301 —— 局部图带信息但只是中等强度，介数在 20 节点规模下噪声过大。**这个结果部分否定了我们自己的设计**：PageRank 相对入度没有优势，所以"基石"判定用两者互证，介数只用于识别 bridge。
- [`docs/官方用例回归报告.md`](docs/官方用例回归报告.md)：3.1/3.2/3.3 逐条给"官方要什么 / 实测是什么"。

---

## 目录结构

```
backend/app/         配置、SQLite、PDF 解析、检索、决策循环、API
backend/tests/       回归测试（隔离数据目录）
frontend/src/        React 工作台
scripts/             验收、评测、数据导入、部署包构建
docs/                技术文档、实验记录、验收报告
samples/             绘图用 CSV 样例
```

---

## 已知边界

写在这里，而不是等人来问：

- **并发写偶发失败**：Windows 上 SQLite WAL 的 `-shm` 独占会导致 `attempt to write a readonly database`。已给全部写点加锁，全量回归 18 轮仍出现 1 次（约 5%），单用户操作未复现。彻底解决要改成单写连接架构。
- **在线演示关闭了 TLS 校验**：发布沙箱的出网证书链不在 certifi 里（同地址 `verify=False` 能通、返回 401）。用 `RF_INSECURE_TLS=1` 显式开启，`/api/health` 的 `tls_verify` 字段如实返回 `false`；本地默认严格校验。
- **多智能体没做**：三个角色（取证者/对比者/脉络追溯者）是同一个循环的三套提示，不是独立智能体。对外称"单 agent + 路由"。
- **公式未结构化**：见上文"设计选择"。

---

## 许可

AGPL-3.0-or-later，全文见 [`LICENSE`](LICENSE)。第三方来源与许可见 [`THIRD_PARTY.md`](THIRD_PARTY.md)。
