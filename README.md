# EvidenceFlow

EvidenceFlow 是面向科研 PDF 的本地问答工作台，支持单篇论文阅读和跨论文比较。

![EvidenceFlow WebUI 的论文问答与证据面板](docs/images/evidenceflow-webui.png)

## 主要功能

- **原文引用**可定位论文和页码，点击即可回读原文片段。
- **检索与重排**使用 BGE-M3、Milvus 向量检索与 BM25、BGE Reranker。
- **WebUI** 支持论文上传、流式回答、取证过程展示和会话历史。

## 本地启动

需要 Python 3.11+、已启动的 Milvus Standalone 和 OpenAI 兼容的模型服务。以下命令在 Windows PowerShell 中执行。

### 1. 安装并配置

```powershell
git clone https://github.com/AercherC/EvidenceFlow.git
cd EvidenceFlow
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[web]"
Copy-Item .env.example .env
```

在 `.env` 中配置 `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL` 和 `MILVUS_URI`。

### 2. 下载检索模型（仅首次）

```powershell
$env:HF_HOME = Join-Path $PWD '.cache\huggingface'
.\.venv\Scripts\hf.exe download BAAI/bge-m3 --exclude "onnx/*"
.\.venv\Scripts\hf.exe download BAAI/bge-reranker-base config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model
```

### 3. 打开工作台

```powershell
.\start-webui.cmd
```

打开 [EvidenceFlow WebUI](http://127.0.0.1:7860)，在「文档库 → 添加 PDF」上传带文字层的论文。索引发布后即可选文提问。扫描件请先做 OCR。
