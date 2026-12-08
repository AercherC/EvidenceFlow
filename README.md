# EvidenceFlow

EvidenceFlow 是一个面向科研 PDF 的本地知识库和问答工作台。它从论文中检索原文证据，回答时给出可点击的引用和页码，便于回查。

![EvidenceFlow WebUI 的论文问答与证据面板](docs/images/evidenceflow-webui.png)

- **论文入库**从有文字层的 PDF 提取正文，清洗后按章节和段落切块，再生成向量。
- **取证问答**先做向量召回，再用重排模型筛选证据。证据不足时，Agent 可以在预算内改写查询或补读原文。
- **WebUI** 显示真实搜索词、命中文档和原文片段，逐步展示答文，校验后提供可点击引用。支持围绕单篇论文提问、复用会话证据。
- **增量更新**在已有正式索引的文档库中添加 PDF，页面显示入库进度。构建成功后自动发布，新文档随即可以检索。

## 快速开始

需要 Python 3.11 或更新版本、可访问此仓库的 GitHub 账号，以及 OpenAI 兼容的 LLM 服务。下面使用 Windows CMD 和 Conda。

### 1. 安装

```cmd
git clone https://github.com/AercherC/EvidenceFlow.git
cd EvidenceFlow
conda create -n evidenceflow python=3.11 -y
conda activate evidenceflow
python -m pip install -e ".[web]"
copy .env.example .env
```

打开 `.env`，填写 `LLM_API_KEY`。使用其他服务时，按服务商配置修改 `LLM_BASE_URL`、`LLM_MODEL` 和 `LLM_THINKING`。向量化和重排在本机运行，生成答案会调用你配置的 LLM 服务。

### 2. 准备模型和首批文档

首次部署时，联网把默认模型下载到项目缓存，再把有文字层的 PDF 放入 `data\source_docs`。

```cmd
set "HF_HOME=%CD%\.cache\huggingface"
hf download BAAI/bge-m3 --exclude "onnx/*"
hf download BAAI/bge-reranker-base config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model
if not exist data\source_docs mkdir data\source_docs
```

入库前先启动可访问的 Milvus Standalone，并在 `.env` 设置 `MILVUS_URI`（默认 `http://localhost:19530`）与 `MILVUS_DB_NAME`（默认 `default`）。

放入 PDF 后，运行命令建立索引。

```cmd
python -m evidenceflow ingest
```

新环境可用这个命令建库，再在 WebUI 浏览和提问。界面里的「添加 PDF」需要已启用生命周期管理的正式索引。只用 `ingest` 建库的环境，可以继续在终端用该命令导入文档。

### 3. 启动 WebUI

Milvus 就绪后，从项目根目录启动工作台。

```cmd
python -m evidenceflow.webui --host 127.0.0.1 --port 7860
```

打开 [http://127.0.0.1:7860](http://127.0.0.1:7860)，从文档库选一篇论文，试问「这篇论文解决了什么问题？作者用哪些实验支持结论？」点击引用可回到对应原文。

WebUI 默认从项目的 `.cache\huggingface` 离线加载检索模型。若页面显示「索引未就绪」，检查 Milvus 服务，并打开 [就绪检查](http://127.0.0.1:7860/readyz)。返回 `ready` 后，在文档库刷新目录即可。

文献改写、续问和索引流程见 [检索、入库与会话](docs/retrieval-workflow.md)。

问答默认启用 `GENERATION_VERIFY_VALUE_BINDINGS`。能唯一定位的原生表格单值可直接读取，单项复核也会检查答值与实引表格的对应关系。复现实验对照时可显式关闭该设置。

### 使用本地 Qwen

本机 RTX 5060 Laptop（8 GB）采用 Embedding 在 CPU、重排和 Qwen 在 GPU 的布局。
先在 Ollama 服务的启动环境设置 `OLLAMA_CONTEXT_LENGTH=8192`、`OLLAMA_NUM_PARALLEL=1`，
启动服务并准备 `qwen3.5:4b`。随后在运行 WebUI 的 PowerShell 中设置以下环境；这些设置不修改已有 `.env`。

```powershell
$env:LLM_BASE_URL = "http://127.0.0.1:11434/v1"
$env:LLM_API_KEY = "local-placeholder"
$env:LLM_MODEL = "qwen3.5:4b"
$env:LLM_THINKING = "auto"
$env:LLM_REASONING_EFFORT = "none"
$env:LLM_PRESENCE_PENALTY = "0.0"
$env:MODEL_DEVICE = "cpu"
$env:RERANKER_DEVICE = "cuda"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
python -m evidenceflow.webui --host 127.0.0.1 --port 7860
```

`LLM_THINKING=auto` 避免发送 DeepSeek 专用字段，`LLM_REASONING_EFFORT=none` 通过 Ollama 的兼容协议关闭思考；
`LLM_PRESENCE_PENALTY=0.0` 允许答案重复原文用词。未配置这两个可选字段时，现有远程服务请求保持原行为。
确认当前服务和模型支持严格 JSON Schema 后，可设 `LLM_STRUCTURED_OUTPUT_MODE=json_schema`。
默认使用 `json_object`。严格协议仍需通过应用的证据校验，服务拒绝请求时会报错。
该设备布局在三道定点问题上已消除超时，回答完整性仍有缺口；这三题不能证明整体 P95 或全部业务达标。

如果要演示完整的 PDF 到引用链路，可以用独立数据库运行[三篇论文的固定问答示例](docs/local-demo.md)，逐题查看答案、页码、耗时和 Trace。

## 技术栈

- 文档解析使用 PyMuPDF、混合切块使用 BGE-M3 分词。
- 检索使用 BGE-M3、Milvus 和 BGE Reranker，WebUI 由 FastAPI 提供，会话证据使用 LangGraph 和 SQLite 保存。

需要让多个 API 或 WebUI 进程共享问答并发上限时，安装 `evidenceflow[redis]` 并配置同一 Redis。 [并发协调流程](docs/retrieval-workflow.md#redis-并发协调)

索引生命周期和评测设计见 [项目规格](PROJECT_SPEC.md)。WebUI 的布局参考了 [SuperMew](https://github.com/icey1287/SuperMew)。
