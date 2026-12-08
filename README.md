# EvidenceFlow

EvidenceFlow 是面向科研 PDF 的本地问答工作台。上传论文后自动建立索引，回答时可点击引文回读原文。

![EvidenceFlow WebUI 的论文问答与证据面板](docs/images/evidenceflow-webui.png)

## 首次安装

需要 Python 3.11+、Milvus Standalone 和 OpenAI 兼容的模型服务。以下命令在 Windows PowerShell 中执行。

```powershell
git clone https://github.com/AercherC/EvidenceFlow.git
cd EvidenceFlow
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[web]"
Copy-Item .env.example .env
```

在 `.env` 填写 `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL` 和 `MILVUS_URI`。下载默认检索模型一次即可。

```powershell
$env:HF_HOME = Join-Path $PWD '.cache\huggingface'
.\.venv\Scripts\hf.exe download BAAI/bge-m3 --exclude "onnx/*"
.\.venv\Scripts\hf.exe download BAAI/bge-reranker-base config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model
```

## 启动 WebUI

```powershell
.\start-webui.cmd
```

也可以双击 `start-webui.cmd`。脚本使用项目虚拟环境。若已有本机 Milvus 启动脚本，在 `.env` 设置 `MILVUS_START_SCRIPT`，WebUI 启动时会按需调用它。通过 `--port 7861` 可改用其他端口。

打开 [http://127.0.0.1:7860](http://127.0.0.1:7860)，在「文档库 → 添加 PDF」上传带文字层的文件。发布后即可选文提问。纯扫描件需要先做 OCR。

[检索、入库与会话](docs/retrieval-workflow.md) · [WebUI 布局参考 SuperMew](https://github.com/icey1287/SuperMew)
