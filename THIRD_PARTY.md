# 第三方组件与文献来源

以下列出原项目记录的主要依赖和可选工具。各版本以随附许可文件与锁文件为准。

| 组件 | 来源 | 上游许可证 | 当前用途 |
|---|---|---|---|
| PyMuPDF | https://github.com/pymupdf/PyMuPDF | AGPL-3.0 / 商业双授权 | PDF文本块、坐标、文档元信息 |
| Tesseract 英文识别数据 | https://github.com/tesseract-ocr/tessdata_fast/tree/4.1.0 | Apache-2.0 | PyMuPDF 内置引擎使用的本地识别数据 |
| llama.cpp | https://github.com/ggml-org/llama.cpp/releases/tag/b12223 | MIT | 可选 Windows 本地推理服务 |
| Qwen2.5-0.5B Instruct 量化权重 | https://ollama.com/library/qwen2.5:0.5b | Apache-2.0 | 本地翻译、检索词生成和原文摘录 |
| FastAPI | https://github.com/fastapi/fastapi | MIT | HTTP API、类型校验、接口文档 |
| Uvicorn | https://github.com/Kludex/uvicorn | BSD-3-Clause | ASGI服务器 |
| HTTPX | https://github.com/encode/httpx | BSD-3-Clause | 可配置模型接口调用 |
| python-multipart | https://github.com/Kludex/python-multipart | Apache-2.0 | 文件上传 |
| python-dotenv | https://github.com/theskumar/python-dotenv | BSD-3-Clause | 本地环境配置 |
| React | https://github.com/facebook/react | MIT | 工作台界面 |
| Vite | https://github.com/vitejs/vite | MIT | 前端开发、构建 |
| TypeScript | https://github.com/microsoft/TypeScript | Apache-2.0 | 前端类型检查 |

鉴于采用PyMuPDF的开源授权，项目按AGPL-3.0-or-later提供源码，发布和网络部署时保留许可证及相应源码获取方式。依赖的实际许可证以各安装版本附带文件为准，完整依赖由锁文件记录。论文PDF拥有各自版权，不因代码许可证而变为AGPL。

## 文献与教材

- Transformer 文本版及扫描样本对应 Vaswani 等的 [Attention Is All You Need](https://arxiv.org/abs/1706.03762)。BERT 摘录与训练条件示例来自 Devlin 等的 [BERT](https://arxiv.org/abs/1810.04805v2)，第 3、13 页。
- 国赛包的 pdf 目录另含 ALBERT、GPT 系列与 Pythia 等测试材料，出处及作者见各文献首页。其余领域语料清单见 [import_corpus.py](scripts/import_corpus.py)。
- 长文档验证使用 Simon J. D. Prince 的 [Understanding Deep Learning](https://github.com/udlbook/udlbook/releases/tag/v5.0.3)，文件名为 UnderstandingDeepLearning_02_09_26_C.pdf。该样本随国赛包提供。
- 语义检索选用 BAAI/bge-small-en-v1.5，按 [fetch_embedding.py](scripts/fetch_embedding.py) 中的模型来源和文件校验设置准备。实验使用的 deepseek-chat 由兼容接口调用。
- 引文元数据取自 OpenAlex、Crossref 等外部服务，实验快照与后续查询可能存在时间差。

## 项目自研部分

证据与页面坐标的关联、工具执行循环、字段级核验、逐句版本比较和研究脉络交互由本项目实现。BM25、RRF、PageRank 等使用已有方法。
