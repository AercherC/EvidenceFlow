# EvidenceFlow 本地论文问答演示

演示使用独立 Milvus 数据库和本地 llama.cpp。六道固定题覆盖正文、原生表格、逐项跨篇、同篇多段、缺少来源和指定论文后仍缺证。每题限 20 秒、5 次模型调用。模型加载和温机在计时前执行。

## 启动

从项目根目录执行。使用已安装 EvidenceFlow 的 Python 环境、可访问的本机 Milvus，以及缓存中的 `BAAI/bge-m3` 和 `BAAI/bge-reranker-base`。三篇 PDF 使用下列版本和文件名，页码按 PDF 物理页从 1 开始。

| 本地文件名 | 论文 PDF |
| --- | --- |
| `transformer.pdf` | [Attention Is All You Need v7](https://arxiv.org/pdf/1706.03762v7) |
| `resnet.pdf` | [Deep Residual Learning for Image Recognition v1](https://arxiv.org/pdf/1512.03385v1) |
| `bahdanau_nmt.pdf` | [Neural Machine Translation by Jointly Learning to Align and Translate v7](https://arxiv.org/pdf/1409.0473v7) |

首次建库时，将三篇 PDF 按表中命名放入 `data/source_docs/demo`。已有演示库可以直接进行问答。

```powershell
python scripts/run_local_demo.py --database ef_local_demo --build-from data/source_docs/demo
```

在另一个 PowerShell 窗口用 llama.cpp 启动本地生成。下面以支持 Qwen3.5-4B 的 `llama-server` 和 Q4_K_M 模型为例，模型路径按实际下载位置填写。若复现带 LoRA 的验收环境，可用 `--lora` 指定已有适配器。

```powershell
llama-server --model "path/to/model-Q4_K_M.gguf" --host 127.0.0.1 --port 18876 `
  --ctx-size 8192 --parallel 1 --gpu-layers 99 --reasoning off --alias evidenceflow-qwen --seed 42
```

`http://127.0.0.1:18876/health` 返回 `ok` 后运行问答。每次指定新的 JSONL 路径，脚本逐题写入答案、引用、预算及 Trace。退出码 `0` 表示全部样例通过，`1` 表示有样例失败。

```powershell
$env:PYTHONIOENCODING = 'utf-8'
python scripts/run_local_demo.py --database ef_local_demo `
  --out work/local-demo-answers.jsonl
```

`--milvus-port` 和 `--llm-port` 可改本机端口。验收使用 CPU Embedding 和 CUDA Reranker，`--reranker-device cpu` 可跑相同用例并检查本机耗时。回环服务使用占位凭据，这条入口由脚本指定库名和模型地址。

## 查看 Trace

读 `[S#]` 对应的 `file_name`、`page_start` 和 `page_end`。在 `agent.scope.resolved` 看目录如何绑定整题和题项，在 `retrieval.branch.completed`、`context.completed` 看哪些候选进入提示词，再对照 `generation.completed` 和 `agent.adaptive.terminated` 的动作、调用数及拒答原因。

原生表格唯一定位行列后可直接读取，表中标注的单位随答案保留。跨篇问答要逐项核对值和所属论文页。引用标签通过校验只表示该标签来自本次允许引用的 Context。

### 本机离线验收

2026-12-07 的本机验收使用含 LoRA 的 Qwen3.5-4B，演示索引共 3 篇、249 块。以下耗时从温机后的单题调用开始计至结果返回，6/6 通过。复跑生成的 JSONL 含每题的原始答案和事件。

| 用例 | 结果与实际引用 | 耗时（秒） | 模型调用 |
| --- | --- | ---: | ---: |
| 正文 | 8 个注意力头，Transformer p5 | 3.20 | 3 |
| 原生表格 | 6.05%，ResNet Table 3，p6 | 0.50 | 0 |
| 逐项跨篇 | 8 个头，Transformer p5。3.8 billion FLOPs，ResNet p7 | 7.30 | 3 |
| 同篇多片段 | 8 个头、Adam，分别引 Transformer p5、p7 | 8.31 | 3 |
| 来源未指明 | 无法确定题目指哪篇论文，停在来源解析 | <0.01 | 0 |
| 指定来源缺证 | 指定 Transformer 后仍无 ImageNet top-1 证据，拒答 | 5.95 | 4 |

- **成功 Trace** 原生表格题先由目录绑定 ResNet，再检索并装入 8 块。`generation.completed` 记录 `llm_called=false`，结果从 Table 3 读得 `6.05% [S2]`。
- **缺证 Trace** Transformer 的 ImageNet top-1 问题在同一论文内完成两次检索，生成仍判 `insufficient_context`，最终 `insufficient_evidence` 且引用为空。
