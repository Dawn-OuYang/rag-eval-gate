# `rag-eval-gate`

面向中文技术文档的**本地优先混合检索问答（Hybrid RAG）、交互式 Web 控制台与自动化回归发布门禁系统**。

将多格式文档入库切块、四档渐进式检索与重排、SSE 流式引用问答、双知识库隔离、零泄漏消融评测、三态发布门禁（`HOLD → REJECT → PASS`）以及双层防篡改 ZIP 证据包整合于同一套轻量引擎中，通过 CLI、HTTP API 与零构建原生 Web 控制台对外提供服务。

---

## 解决什么问题

- **检索质量难量化**：通过固定语料、零泄漏 200 题基准集与四档策略横向消融，将 `Recall@5`、`MRR@5`、域外拒答准确率、误拒率与延迟指标固化为可复现的发布门禁，避免调参或升级模型造成静默退化。
- **大模型幻觉与越界引用**：在检索阶段设置按策略校准的拒答门槛（域外问题零 LLM 调用直接拒答），生成阶段自动校验 `[n]` 引用下标合法性，无 Key 或上游异常时无缝回退确定性抽取模式。
- **评测结果难自证**：每次评测产出确定性 ZIP 证据包，提供「SHA-256 文件清单校验 + `items.jsonl` 逐题数学重算」双层验签，识别单字节篡改与指标伪造。
- **错题排障成本高**：内置六类错因自动归类与单题四档 `top_k=20` 同题重放，直接定位问题出在召回、融合、精排还是阈值拦截阶段。

---

## 系统架构

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg">
  <img alt="rag-eval-gate 系统架构总览" src="docs/assets/architecture-light.svg" width="100%">
</picture>

> 核心链路：原生 Web 控制台与 CLI 接入 FastAPI 同步引擎；检索与流式问答全走只读不可变内存快照，域外问题零 LLM 调用直接拒答，仅在未拒答且配置 `RAG_LLM_*` 时调用外部模型；基准库只读保护与演示库物理隔离，评测结果落盘为确定性 ZIP 证据包并支持 SHA-256 + 逐题重算双层验签。  
> 在线体验交互式版本（支持 3 条导览视角、深浅切换与 GitHub 源码行号跳转）：[打开交互式架构图](https://dawn-ouyang.github.io/rag-eval-gate/architecture.html)

---

## 核心功能

### 1. 多格式文档入库与双知识库隔离
- **多格式解析与结构化切块**：支持 Markdown（标题栈感知与代码块围栏保护，`CHUNK_SIZE=500, OVERLAP=80`）、PDF（逐页提取，自动拦截扫描件、加密、乱码与超页文件）和 TXT（UTF-8 / GB18030 自动解码）。
- **内容哈希向量缓存**：按 `(text_sha, model_id)` 持久化 float32 向量，重复建库跳过已算片段。
- **双库隔离**：只读**基准库**（`data/rag.db`）保障评测结果可复现；可写**演示库**（`data/playground.db`）支持前端拖拽批量上传、切片预览、删除与自动重建索引。

### 2. 四档混合检索与流式引用问答
- **四档检索策略**：`bm25`（中文词法）→ `vector`（语义向量）→ `hybrid`（RRF `k=60` 融合）→ `hybrid_rerank`（Cross-Encoder 精排）。
- **流式问答与边注溯源**：基于 SSE 协议（`hits → meta → token* → done | error`）实时输出回答，点击正文 `[n]` 引用角标可联动定位右侧原文边注并翻看前后相邻切片。
- **灵活接入大模型**：仅通过环境变量读取 OpenAI 兼容接口（`RAG_LLM_BASE_URL` / `RAG_LLM_API_KEY` / `RAG_LLM_MODEL`）；未配置时自动运行抽取模式，设置 `RAG_OFFLINE=1` 时进入完全离线模式。

### 3. 消融评测、三态门禁与防篡改验签
- **三态短路门禁**：严格按 `HOLD(exit 20) → REJECT(exit 10) → PASS(exit 0)` 裁决，先校验数据指纹、索引完整性与工作区状态，再判定绝对底线与相对基线退化。
- **同条件消融对比与分题型分析**：按 `(dataset_sha256, index_sha256, top_k, policy_sha256)` 自动分组，支持全集与分题型（专有名词 / 口语改写 / 多点聚合 / 域外拒答）指标切换及 SVG 图表对比。
- **双层防篡改证据包**：`rag-gate verify` 与 Web 端「一键验签」同时核验 7 项核心产物 SHA-256（篡改返回 `exit 30`）并从 `items.jsonl` 独立重算指标与门禁结论（不符返回 `exit 31`）。
- **错题诊断与重放**：支持后台异步评测与协作式取消、六类错因筛选及单题四档 `top_k=20` 召回轨迹重放。

---

## 技术栈

| 层次 | 选型 | 说明 |
| --- | --- | --- |
| 后端与服务 | `Python 3.10+`、`FastAPI`、`Uvicorn`、`Pydantic v2`、`httpx` | 轻量同步架构，零重型黑盒 RAG 框架 |
| 检索与模型 | 自研中文 BM25、`fastembed`、`ONNX Runtime`、`NumPy` | `BAAI/bge-small-zh-v1.5` 向量 + `BAAI/bge-reranker-v2-m3-int8` 精排 + RRF 融合 |
| 解析与存储 | `SQLite`（WAL）、`pypdf`、`PyYAML` | 写锁串行 + 内存只读不可变索引快照（读路径零锁）+ 向量缓存 |
| Web 控制台 | 原生 `HTML5 / CSS3 / ES Modules`、手写 SVG、Fetch SSE | 零前端构建依赖、严格 CSP 隔离、无外部 CDN |
| 容器与测试 | `Docker`、`Docker Compose`、`pytest`、`pytest-cov` | 一键容器化启动 + 离线单测与仓规/前端静态守卫 |

---

## 实测基准效果

基准语料共 **246 篇**中文技术文档（**3,093** 切块，来自 `fastapi` `0.115.12` 与 `docker_practice` `c462da8`），评测集 `data/eval/bench_200.json`（200 题）与阈值校准集 `data/eval/dev_40.json`（40 题）零重叠：

| 策略 | 门禁结论 | `recall@5` | `mrr@5` | `refusal_acc` | `false_refusal` | `p50 (ms)` | `p95 (ms)` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | `REJECT` | 0.7389 | 0.6031 | 0.9000 | 0.3833 | 4.12 | 8.04 |
| `vector` (`bge-small-zh-v1.5`) | `REJECT` | 0.5194 | 0.4091 | 0.9500 | 0.1833 | 5.41 | 7.21 |
| `hybrid` (RRF `k=60`) | `REJECT` | 0.7222 | 0.5703 | 0.9500 | 0.1833 | 11.10 | 17.12 |
| `hybrid_rerank` (+ INT8 Reranker) | **`PASS`** | **0.8333** | **0.7459** | **1.0000** | **0.0667** | 4,368.06 | 5,633.17 |

详细消融分析、容器启动日志与在线大模型流式实测数据见 [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)。

---

## 快速开始

### 方式一：本地运行（Python 3.10+ / `uv`）

```powershell
# 1. 创建虚拟环境并安装依赖
uv venv --python 3.10 .venv
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"

# 2. 纯离线运行测试与静态守卫（无需下载模型）
$env:RAG_OFFLINE = "1"
.venv\Scripts\python.exe -m pytest -q --cov=rag_eval_gate --cov-fail-under=85
```

运行完整检索、评测与 Web 控制台：

```powershell
Remove-Item Env:RAG_OFFLINE -ErrorAction SilentlyContinue
$env:FASTEMBED_CACHE_PATH = "$PWD\.cache\fastembed"

# 拉取语料、初始化数据库并构建索引
.venv\Scripts\python.exe scripts/build_corpus.py
.venv\Scripts\rag-gate.exe init-db
.venv\Scripts\rag-gate.exe ingest data/corpus/raw
.venv\Scripts\rag-gate.exe index build --embed-backend bge

# 检索 / 运行门禁 / 校验 ZIP 证据包 / 启动 Web 控制台
.venv\Scripts\rag-gate.exe search "FastAPI 路由前缀 APIRouter" --strategy hybrid_rerank
.venv\Scripts\rag-gate.exe eval run --strategy hybrid_rerank --policy policies/default.yaml --out dist
.venv\Scripts\rag-gate.exe verify dist\<run_id>.zip
.venv\Scripts\rag-gate.exe serve --preload
```

启动后访问 `http://127.0.0.1:8000` 即可使用 Web 控制台（`#/ask` 智能问答、`#/docs` 文档管理、`#/eval` 评测看板）。

### 方式二：Docker Compose 启动

```bash
# 可选：复制模板并填入自己的 OpenAI 兼容模型 Key（不填则自动使用抽取模式）
cp .env.example .env

# 构建并启动服务（默认映射 127.0.0.1:8000）
docker compose up --build
```

---

## 常用 CLI 与 HTTP API 速查

- **CLI（`rag-gate`）**：`init-db`、`ingest`、`index build`、`search`、`ask`、`eval run`、`eval ablation`、`baseline set`、`verify`、`guard leak`、`serve [--preload]`
- **基础检索与文档接口**：
  - `GET /api/v1/health`、`GET /api/v1/status`
  - `GET /api/v1/documents`、`POST /api/v1/documents`、`POST /api/v1/documents/upload`、`GET/DELETE /api/v1/documents/{doc_id}`
  - `GET /api/v1/documents/{doc_id}/chunks`、`GET /api/v1/chunks/{chunk_id}`、`POST /api/v1/index/rebuild`
  - `POST /api/v1/search`、`POST /api/v1/ask`（支持 JSON 与 SSE 流式响应）
- **评测、验签与诊断接口**：
  - `GET/POST /api/v1/eval/runs`、`GET /api/v1/eval/runs/{run_id}`、`GET /api/v1/eval/runs/{run_id}/report`
  - `POST /api/v1/eval/runs/{run_id}/verify`、`GET /api/v1/eval/runs/{run_id}/bundle`
  - `GET /api/v1/eval/runs/{run_id}/items`、`GET /api/v1/eval/runs/{run_id}/items/{qid}`、`POST /api/v1/eval/runs/{run_id}/items/{qid}/replay`
  - `POST /api/v1/eval/jobs`、`GET /api/v1/eval/jobs/{job_id}`、`POST /api/v1/eval/jobs/{job_id}/cancel`

---

## 仓库目录与延伸文档

```text
rag-eval-gate/
├── src/rag_eval_gate/        # 检索、切块、门禁、证据包、FastAPI 服务与原生 Web 控制台
├── policies/                 # 门禁策略配置（default.yaml）
├── data/                     # 基准题库（bench_200 / dev_40）、基线与语料元数据
├── scripts/                  # 语料拉取、题库校验与在线 API 冒烟脚本
├── tests/                    # 离线单测、API/并发测试与静态守卫
├── docs/                     # 系统架构图（SVG / 交互式 HTML）、实验报告与动手微实验文档
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

- 在线交互式架构图：[https://dawn-ouyang.github.io/rag-eval-gate/architecture.html](https://dawn-ouyang.github.io/rag-eval-gate/architecture.html)
- 实验记录与指标详情：[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)
- 动手微实验教程：[docs/LAB_GUIDE.md](docs/LAB_GUIDE.md)
- 第三方语料许可说明：[data/corpus/NOTICE.md](data/corpus/NOTICE.md)
