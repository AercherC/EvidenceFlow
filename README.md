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

也可以双击 `start-webui.cmd`。脚本默认使用项目虚拟环境。若已有本机 Milvus 启动脚本，在 `.env` 设置 `MILVUS_START_SCRIPT`，WebUI 启动时会按需调用它。通过 `--port 7861` 可改用其他端口。

会话历史保存在当前 `INDEX_STATE_PATH` 对应的工作台 SQLite 中。同一工作区重启或更换端口后，历史栏仍可读取已保存的问答。如果当前 Python 无法写入会话库，可以在启动脚本前设置 `WORKBENCH_PYTHON`，指向已安装项目依赖且可写入该文件的解释器。

打开 [http://127.0.0.1:7860](http://127.0.0.1:7860)，在「文档库 → 添加 PDF」上传带文字层的文件。发布后即可选文提问。纯扫描件需要先做 OCR。

日常问答默认使用 `AGENT_NAVIGATION_POLICY=adaptive`。按题项范围执行固定首搜并尝试作答。有明确证据缺口且能定位论文时，执行一次篇内搜索或原文回读，再合成答复。Wiki 和目录提供定位线索。答案引用对应 PDF 原文。

索引发布后，后台使用当前配置的 LLM 为新论文整理双语主题词、方法与实验导航卡片，并保留原文未变的既有卡片和审核状态。模型只选原文编号，系统保存对应的 PDF 页码和逐字片段。设置 `WIKI_AUTO_UPDATE=false` 可关闭自动整理。整理失败后可运行 `python scripts/publish_wiki.py --refresh` 补齐当前版卡片。
