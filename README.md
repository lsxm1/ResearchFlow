# ResearchFlow 科研证据工作台

[在线演示](https://researchflow-reader.app.workbuddy.host/?sharecode=EJABCGDLWS)　[作品介绍](docs/作品介绍.md)　[技术文档](docs/ResearchFlow技术文档.pdf)　[实验索引](docs/实验索引.md)　[持续集成](https://github.com/lsxm1/ResearchFlow/actions/runs/51734270958)

**从一条回答回到支撑它的原文。** ResearchFlow 面向文献调研和复现实验。它按论文、模型和指标整理证据，让读者核对表格行、对照不同版本，并沿引用关系继续阅读。

## 第一次体验

1. 打开演示站，选中 BERT 原论文 1810.04805。提问“请比较 BERT-Base 和 BERT-Large 的参数量、Cloud TPU 数与芯片数，标明出处”。
2. 点击参数与设备的引文，核对第 3 页和第 13 页。Base 的 16 指芯片数，Large 的 16 指 Cloud TPU 数。
3. 在版本对比中展开 Transformer v1 和 v7，查看 115 处内容变化。再从引用图谱选择一篇基石文献，查看两个指标的入选理由。

![工作台与原文阅读](docs/shots/02-任务结果.png)

## 架构与目录

| 入口 | 职责 |
|---|---|
| frontend/src/ | React、TypeScript、Vite。显示 PDF、任务事件、引用和图谱。 |
| backend/app/documents.py、structure.py | PyMuPDF 与 Tesseract 解析文本和扫描件，保留坐标，按表格行取证。 |
| backend/app/retrieval.py、semantic.py | BM25 与本地语义向量按排名融合，支持 LSA 回退。 |
| backend/app/loop.py、router.py、tools.py | 单个 ReAct Agent 选择取证、对比或脉络追溯角色，在预算内调用工具。 |
| backend/app/qa_facts.py、comparison.py | 辅助核对数值和归属，为跨论文表格保存各自的出处。 |
| backend/app/db.py、main.py、stream.py | SQLite WAL、FastAPI 与 SSE，负责保存资料、接收任务和推送进度。 |
| scripts/、backend/tests/、pdf/ | 样本导入、场景验收、实验脚本与回归用例。 |

## 启动

在项目根目录运行。建议使用 Python 3.12、Node.js 20 和 npm。Windows PowerShell 可依次运行以下命令。

~~~powershell
.\setup.ps1
.\start.ps1
~~~

手动构建可使用以下命令，建议在独立 Python 环境中运行。

~~~bash
python -m pip install -r backend/requirements-lock.txt
cd frontend
npm ci
npm run build
cd ..
python run_server.py
~~~

也可运行 `docker compose up --build`。浏览器访问 <http://127.0.0.1:8000>。首次部署后上传 PDF，等待解析状态变为 ready。演示站预置文献与本地新库相互独立。

### 配置模型

从 .env.example 创建本地 .env。使用兼容接口时设置 RF_MODEL_MODE=openai_compatible、RF_MODEL_BASE_URL、RF_MODEL_NAME 和 RF_MODEL_API_KEY。密钥留在运行环境。设置 RF_MODEL_MODE=disabled 可体验本地证据模式。参见[部署指南](docs/部署指南.md)。

## 运行验证

~~~bash
python -m unittest discover -s backend/tests -p "test_*.py"
ruff check backend scripts
~~~

cb42af1 的后端回归共 343 项，337 项通过、6 项跳过。场景自测需要先准备样本和模型，步骤见[项目自测记录](docs/场景用例回归报告.md)。[提示词审计](docs/Prompt审计记录.md)列出 9 处调用与 20 条决策规则。

## 作者与来源

2026 第九届传智杯 AI 大模型创新应用挑战赛，西安交通大学研究生组，李旭个人参赛。国赛版在本人省赛作品上继续开发。李旭负责需求、架构、实验与验收。GPT 系列工具和 DeepSeek 辅助编程与重构，AI 工具还参与了方案复核和文稿整理。省赛版本保存在 [backup-provincial-2026-11-16](https://github.com/lsxm1/ResearchFlow/tree/backup-provincial-2026-11-16)。

代码许可见 [LICENSE](LICENSE)，论文、教材、模型和依赖来源见 [THIRD_PARTY.md](THIRD_PARTY.md)。
