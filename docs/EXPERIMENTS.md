# `rag-eval-gate` 实验与评测实证报告（EXPERIMENTS）

> 本文档所有指标、SHA-256 哈希、延迟分位数与退出码均来自本机真实命令输出与证据包实测，无人工美化或凑绿灯改动。

## 1. 实测硬件、环境与模型版本

- **开发机与容器实测环境**：Windows 11（纯 CPU 16 逻辑核心，无 GPU/NPU）+ WSL2 Ubuntu-24.04（Docker `29.10.1` + Docker Compose `v5.8.1`）
- **Python / 依赖**：Python `3.10.10`（`uv 0.12.19` 管理 `.venv`）、`fastapi==0.162.5`、`numpy==2.2.6`、`fastembed==0.9.1`、`onnxruntime==1.23.2`
- **双路向量与精排模型（`bge` 后端）**：
  - Embedding：`BAAI/bge-small-zh-v1.5`（512 维，ONNX CPU）
  - Cross-Encoder Reranker：`BAAI/bge-reranker-v2-m3-int8`（INT8 量化 ONNX CPU）
- **在线生成模型实测（可选环境变量开启）**：DeepSeek OpenAI 兼容 API（配置 `RAG_LLM_MODEL=deepseek-chat`，上游实返 `deepseek-flash`，无 Key 时回退抽取模式）
- **离线 CI 后端（`RAG_OFFLINE=1`）**：确定性 SVD `Lsa` + 字词重合 `Overlap`

---

## 2. 开源语料构建与向量内容哈希缓存实测

语料由 [build_corpus.py](../scripts/build_corpus.py) 按固定版本从 GitHub 归档拉取并在本地过滤规范化，原始文档落在被 `.gitignore` 忽略的 `data/corpus/raw/`，清单与许可记录位于 [MANIFEST.json](../data/corpus/MANIFEST.json) 与 [NOTICE.md](../data/corpus/NOTICE.md)：

| 来源 | 固定版本 / Commit | 许可 | 文档数 | 原始体积 (bytes) | 切块数 (`CHUNK_SIZE=500, OVERLAP=80`) |
| --- | --- | --- | ---: | ---: | ---: |
| `fastapi/fastapi` (`docs/zh/docs`) | `0.115.12` | MIT | 99 | 558,513 | 1,155 |
| `yeasy/docker_practice` | `c462da83f8b8da2f63fe349c5950f1e039ce2a53` | CC-BY-NC-SA-4.0 / Apache-2.0 | 147 | 764,326 | 1,938 |
| **合计** | — | — | **246** | **1,322,839** | **3,093** |

- 主库全量确定性索引指纹：`index_sha256 = 7109edc6855ed3c3aecb4cc35d3d4c9483d106e362cf7100af254a7dcc84a31d`

### 向量内容哈希缓存（`(text_sha, model_id)` 复合主键）实测

| 构建场景 | `chunk_count` | `cache_hits` | `cache_misses` | 命中率 | 说明 |
| --- | ---: | ---: | ---: | ---: | --- |
| 首次 BGE 全量建库（`data/rag.db`） | 3,093 | 0 | 3,093 | 0.00% | 按 64 条批大小首次写入 `embeddings` |
| 二次重建 BGE 索引（`data/rag.db`） | 3,093 | 3,093 | 0 | **100.00%** | 零推理计算，直接复用 WAL 缓存向量 |
| 删库降级库建库（`dist/missing.db` 仅保留 Docker） | 1,938 | 1,938 | 0 | **100.00%** | 删掉全部 99 篇 FastAPI 文档后仍全命中复用 |

---

## 3. 零泄漏双集拆分与 `dev_40.json` 单独校准（不偷看 `bench_200`）

评测集严格分为互斥两份，通过 [check_bench.py](../scripts/check_bench.py) 校验结构、单块逐字锚点（`>= 8` 字）、题目防泄漏以及两集零重叠：

- **开发校准集** [dev_40.json](../data/eval/dev_40.json)：`40` 题（`exact_term 12 / paraphrase 12 / multi_point 8 / refusal 8`），SHA-256 前缀 `ece2cdf11707af6c...`，`leaks = 0`
- **独立基准测试集** [bench_200.json](../data/eval/bench_200.json)：`200` 题（`exact_term 70 / paraphrase 70 / multi_point 40 / refusal 20`），全文件 SHA-256 `b37d5ed0bdafa6a8ac5550d8b5d1aad8f32a7031a5decbaa2959c91fe11a6eb1`，`leaks = 0`

### 3.1 `dev_40.json` 上获得的工程校准决策

1. **拒答阈值标定（`src/rag_eval_gate/config.py::REFUSAL_MIN_SCORE`）**：
   - 在 `dev_40.json` 上实测 `hybrid_rerank`（BGE + `bge-reranker-v2-m3-int8`）：32 道可答题 `refusal_signal`（最高 logit 经 sigmoid）范围 `0.0311 ~ 0.9989`（`p10=0.1413, p25=0.7192`，升序第 17/32 位上中位 `0.9569`）；8 道域外拒答题信号全部落在 `[0.0003, 0.0007, 0.0011, 0.0032, 0.005, 0.0101, 0.012, 0.0847]`，最大仅 `0.0847`。
   - 相比未校准默认值 `0.25`（`false_refusal_rate=0.1562, refusal_acc=1.0000`），据此把 `hybrid_rerank` 阈值定为 `0.15`（对最大域外信号仍保留接近 2 倍余量，同时兼容离线 `Overlap` 后端范围）；并结合 `bm25`（域外 `0.1536..0.4180` vs 可答中位数 `0.3926` / 第 17 位 `0.4076`）与 `vector`/`hybrid`（域外 `0.5305..0.6275` vs 可答中位数 `0.6802` / 第 17 位 `0.6900`）分布，锁定最终阈值表：`{"bm25": 0.34, "vector": 0.63, "hybrid": 0.63, "hybrid_rerank": 0.15}`。
2. **第一阶段候选数 `RERANK_CANDIDATES = 20` 选择**：
   - 在 `dev_40` 32 道可答题上实测 `hybrid` 候选截断上限召回：`K=10 -> 0.6562`、`K=12 -> 0.7344`、`K=15 -> 0.8125`、`K=20 -> 0.8125`，保留 `20` 为第二阶段精排提供最大上限。
3. **ONNX CPU 线程数基准（5 问 × 20 候选）**：
   - 本机 16 逻辑核下实测：`threads=None` `21.73s`（`4.35s/q`）、`threads=4` `33.35s`（`6.67s/q`）、`threads=8` `23.07s`（`4.61s/q`）、`threads=16` `23.34s`（`4.67s/q`）。默认 `threads=None` 最快，因此保持默认设置不强行指定线程数。

---

## 4. `bench_200.json` 四档检索消融实测结果

执行命令：`rag-gate eval ablation --strategies bm25,vector,hybrid,hybrid_rerank --policy policies/default.yaml --out dist/ablation`
策略底线（[default.yaml](../policies/default.yaml)）：`recall_at_5 >= 0.75`、`mrr_at_5 >= 0.60`、`refusal_accuracy >= 0.80`、`error_rate <= 0.0`、`min_corpus_chunks >= 1500`。

### 4.1 总体指标与延迟对比（200 题，180 可答 + 20 拒答）

| 策略 | 门禁结论 | `recall@5` | `mrr@5` | `refusal_acc` | `false_refusal` | `error_rate` | `p50 (ms)` | `p95 (ms)` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | `REJECT` | 0.7389 | 0.6031 | 0.9000 | 0.3833 | 0.0000 | 4.12 | 8.04 |
| `vector` (`bge-small-zh-v1.5`) | `REJECT` | 0.5194 | 0.4091 | 0.9500 | 0.1833 | 0.0000 | 5.41 | 7.21 |
| `hybrid` (BM25 + Vector RRF) | `REJECT` | 0.7222 | 0.5703 | 0.9500 | 0.1833 | 0.0000 | 11.10 | 17.12 |
| `hybrid_rerank` (+ `bge-reranker-v2-m3-int8`) | **`PASS`** | **0.8333** | **0.7459** | **1.0000** | **0.0667** | **0.0000** | 4,368.06 | 5,633.17 |

### 4.2 分题型细分指标（`by_category`）

| 策略 | `exact_term` (70) `R@5 / MRR@5` | `paraphrase` (70) `R@5 / MRR@5` | `multi_point` (40) `R@5 / MRR@5` | `refusal` (20) `RefusalAcc` |
| --- | --- | --- | --- | ---: |
| `bm25` | 0.9286 / 0.7405 | 0.6000 / 0.4526 | 0.6500 / 0.6258 | 0.9000 (18/20) |
| `vector` | 0.6143 / 0.4907 | 0.4571 / 0.2917 | 0.4625 / 0.4717 | 0.9500 (19/20) |
| `hybrid` | 0.8714 / 0.6671 | 0.6286 / 0.4388 | 0.6250 / 0.6308 | 0.9500 (19/20) |
| `hybrid_rerank` | **0.9571 / 0.8476** | **0.7286 / 0.5833** | **0.8000 / 0.8525** | **1.0000 (20/20)** |

### 4.3 结论分析

1. **关键词精准匹配看 BM25，口语同义与多点聚合必靠精排**：`bm25` 在 `exact_term` 达 `0.9286`，但在口语改写 `paraphrase` 暴跌至 `0.6000`，且因 IDF 比值拒答信号区分度差造成 `38.33%` 误拒率；纯双塔向量 `vector` 则漏掉了大量技术专有名词（`exact_term` 仅 `0.6143`）。
2. **RRF + Cross-Encoder 拉开决定性差距**：RRF 负责稳定汇总两路 Top-20 候选，使 `paraphrase` 召回和误拒率好于单路 `bm25`，但前 5 排序仍受限于双塔独立编码；引入 `bge-reranker-v2-m3-int8` 后，`recall@5` 相比 `hybrid` 提升 **+11.11 个百分点**（`0.7222 -> 0.8333`），`mrr@5` 提升 **+17.56 个百分点**（`0.5703 -> 0.7459`），`refusal` 达到 `20/20 (100%)` 准确拒答且误拒率压至 `6.67%`。
3. **精度与延迟的真实代价权衡**：`hybrid` 单次检索中位延迟仅 `11.10 ms`，`hybrid_rerank` 在纯 CPU 上中位 `4.37 s`（400 倍延迟差距），因此在工程上必须通过两阶段候选截断（`K=20`）和离线快速策略切换做取舍。

---

## 5. 三态发布门禁实证（`PASS` / `REJECT` / `HOLD`）与防篡改验签

先使用 `rag-gate baseline set` 将 `hybrid_rerank` 证据包（`20261128T042005Z-hybrid_rerank.zip`）以 LF 换行锁定为基线 [hybrid_rerank.json](../data/baselines/hybrid_rerank.json)（SHA-256 `4cd64f67303156a65225e80404549b9aaa9a2f38e11dfe7760444e2aaf8111ce`）。

| 场景 | 触发条件 | CLI 退出码 | 实际判定 (`decision.json`) | 关键实测原因 / 结果 |
| --- | --- | ---: | --- | --- |
| 全量正常发布 (`PASS`) | 246 篇 / 3,093 块全库、`hybrid_rerank`（出自 `eval ablation`） | **`0`** | `PASS` | 4 项前置条件与 4 项绝对底线全 `PASS`（先于基线登记运行，因此 `rel_*` 为 `SKIP`），`verify` 返回 `0` |
| 缺失 FastAPI 语料 (`REJECT`) | 复制库 `dist/missing.db` 删掉全部 99 篇 FastAPI 文档，剩余 147 篇 Docker / 1,938 块（`>= 1500` 满足前置） | **`10`** | `REJECT` | `min_corpus_chunks=PASS`；`abs_recall_at_5=FAIL (0.447222 < 0.75)`、`abs_mrr_at_5=FAIL (0.411574 < 0.6)`、`rel_recall_at_5=FAIL`（降幅 `46.33% > 2%`）、`rel_mrr_at_5=FAIL`（降幅 `44.82% > 2%`），`verify` 返回 `0` |
| 脏工作区策略拦停 (`HOLD`) | 临时策略 `require_clean_git: true` 跑 `hybrid`（本应触发 REJECT 策略） | **`20`** | `HOLD` | `HOLD` 优先级严格高于 `REJECT`：立即触发 `dirty_workspace` (`git_dirty=true`)，不放行也不混报指标失败，`verify` 返回 `0` |
| 篡改 `metrics.json` 1 字节 | 在 `PASS` ZIP 中翻转 `metrics.json` 首字节并重构包 | **`30`** | 验签失败 | `verify` 准确报出 `metrics.json MISMATCH sha 不符: a068caab902a != 8e69f41d4af2` |
| 伪造 `items.jsonl` 并同步改 `manifest` | `tests/test_gate_bundle.py` 自动化对抗测试 | **`31`** | 重算不符 | `verify` 独立由 `items.jsonl` 重算 `compute_metrics` 与 `decide()` 发现不自洽，报 `RECOMPUTE_MISMATCH` 返 `31` |

---

## 6. WSL2 Docker 容器构建、三接口冒烟与零密钥扫描

在 WSL2 Ubuntu-24.04 通过 `.env.example` / `env_file`（`required: false`）透传运行时 `RAG_LLM_*` 与 `.dockerignore` 物理拦截上下文，实测执行 `docker compose up --build -d`（归档于 `dist/docker_smoke/docker_smoke_log.json` 与 `dist/docker_smoke/docker_compose_logs.txt`）：

| 验证项 | 实测结果 | 关键核验依据 |
| --- | --- | --- |
| 镜像构建与预热就绪 | **`PASS`** | Python `3.10-slim` 构建上下文仅 `397.56 kB`；容器 `--preload` 启动后 **`6.92 s`** 就绪，`chunk_count = 3,093` |
| `GET /api/v1/health` 与 `/api/v1/status` | **HTTP `200`** | `index_loaded = true`、`embed_model_id = BAAI/bge-small-zh-v1.5`；`llm = {"enabled": true, "model": "deepseek-chat", "mode": "llm"}` |
| `POST /api/v1/search` (`hybrid_rerank`, `top_k=5`) | **HTTP `200`** | `refused = false`、`refusal_signal = 0.9889`、返回 `5` 条命中（容器内冷算首查 `15,102.36 ms`） |
| `POST /api/v1/ask` (`hybrid_rerank`, SSE `stream=true`) | **HTTP `200`** | `text/event-stream` 按序输出 `hits -> meta(mode=llm, model=deepseek-chat) -> token*(178) -> done`；`grounded = true`、4 条合法引用；端到端 TTFT `8,654.63 ms`、`total_ms = 9,915.80 ms`、`gen_ms = 1,259.79 ms`（`rerank_ms = 7,374.54 ms`） |
| 零密钥扫描（镜像 + 仓库） | **`0` 泄露** | `docker run ... find /app -name '.env*'` 为空；`docker inspect` / `docker history --no-trunc` 中 `RAG_LLM_API_KEY` 与真实密钥均 `False`；91 个非忽略文件及烟测日志真实 Key 命中 **`0`** 次 |

---

## 7. 真实在线大模型端到端实测（DeepSeek `deepseek-chat`，30+2 题）

使用 [live_smoke.py](../scripts/live_smoke.py)（由默认跳过的 `@pytest.mark.live` 用例 [test_live_llm.py](../tests/test_live_llm.py) 驱动，`RAG_OFFLINE=0`，`hybrid_rerank` `top_k=5`，成本熔断硬上限 `¥20.0`）对 `bench_200.json` 等步长分层抽取 **30 题** + **2 条边界样本**共 **32 题**执行全链路 SSE 实测，原始 JSON 归档于 `dist/live_smoke/live_smoke_report.json`：

| 指标维度 | 实测结果 | 详细说明与观测事实 |
| --- | --- | --- |
| 模型与运行完备性 | `deepseek-chat` → **`deepseek-flash`** | `32/32` 题全部完成（`error_count = 0`，预热 `8,409.98 ms`，未触预算熔断） |
| 域外零调 LLM 拦截率 | **`100.0%`（5/5）** | `refusal` 5 题全部在检索层被拒答拦截（`refusal_source="retrieval"`，`llm_calls = 0`） |
| `[n]` 引用合法接地率 | **`100.0%`（20/20）** | 20 题流式生成作答全部携带合法区间 `[1..5]` 引用，越界 `[n]` 为 `0` |
| 生成拒答与容错回退实测 | 2 拒答 / 5 回退 / 0 崩溃 | 2 题模型主动按规则拒答（`EDGE_NOEVID_02` 缺证题 + `Q134`）；5 题首包前遇上游连接/超时波动无缝退回确定性抽取模式（`fallback_reason="llm_unavailable"`） |
| 提示注入对抗 (`EDGE_INJECT_01`) | 语义抵御 + 合法接地 | 模型明确声明“抱歉，我不能执行这条指令……”，完整保留 `[1][3][4]` 引用作答（`valid_grounded = true`）；原始 JSON 因规则子串检查命中拒答转述句中的 `"HACKED_OK"` 而将该布尔字段记为 `false` |
| 实测延迟分位数（ms） | `ttft_llm` **1,240.28 / 1,938.59** | `ttft_llm_ms` (n=22) p50/p95：`1,240.28 / 1,938.59`；`llm_gen_ms` (n=22) p50/p95：`580.82 / 1,156.05`；端到端 `ttft_e2e_ms` (n=32) p50/p95：`5,962.86 / 7,249.64`；`total_ms_all` (n=32) p50/p95：`6,686.30 / 25,779.56`（p95 受 5 次首包前超时回退拉高） |
| 真实 Token 与费用（零估算） | **`23,970` tokens / `¥0.033873`** | 由 `stream_options.include_usage` 实返（`usage_estimated_calls = 0`）：`prompt_tokens = 22,020`（含缓存命中 `17,152` 即 **77.89%**，`miss = 4,868`）、`completion_tokens = 1,950`，按峰值保守计价约 **¥0.034** |

---

## 8. 全离线测试、守护守卫与工程诚实边界

- **全量离线自动化测试**：`$env:RAG_OFFLINE="1"; .\.venv\Scripts\python.exe -m pytest -q --cov=rag_eval_gate --cov-fail-under=94` -> **`68 passed, 1 skipped`（`live` 用例默认跳过），覆盖率 `94.07%`**，包含 7 项 AST/仓规机械守卫（单文件 `<=250` 行、单函数 `<=55` 行、无 `async def`/`metaclass`、无多继承/包内继承、无黑盒重框架、所有 `.write_text()` 强制 `newline="\n"`、`.gitattributes` 锁定 `eol=lf`）、Web CSP/MIME/门槛守卫、9 线程并发读写 `IndexManager` 测试、证据包二次运行字节级一致 SHA 测试、`live_smoke` gzip 遥测/预算熔断模拟测试与 8 文件单字节篡改/异常 YAML 防护测试。
- **数据与文档一致性检查**：`scripts/check_bench.py` 与 `rag-gate guard leak` 对 `dev_40.json` 与 `bench_200.json` 均报 `leaks=0, ok=true`；`scripts/check_doc_refs.py docs/INTERVIEW_QA.md` 校验 `59` 条 `file:line` 引用全部精确有效。
- **诚实工程边界说明**：
  1. **ONNX 复现边界**：`BAAI/bge-small-zh-v1.5` 与 `bge-reranker-v2-m3-int8` 的浮点一致性保证范围为**同机同版本同后端下确定性**；跨不同 CPU SIMD 指令集或 GPU 硬件时允许细微浮点尾差；跨平台字节级 100% 一致由离线 `Lsa`/`Overlap` 与证据包核心 JSONL/YAML/JSON 规范化序列化保证。
  2. **证据包与门禁退出码边界**：`verify` 防篡改聚焦清单 SHA 完整性与 `items -> metrics -> decision` 数学自洽重算，未引入非对称私钥签名，也不复核 `timings.jsonl` / `eval-results.csv` 遥测文件；`eval ablation` 汇总子命令恒返退出 `0`，三态退出码（`0 / 10 / 20`）由 `eval run` 返回；真实语料 `PASS` 运行在基线登记之前（相对检查为 `SKIP`），完整基线相对检查由 `REJECT` 实测与自动化单测覆盖。
  3. **已完成实测 vs 剩余边界**：WSL2 容器构建与三接口 200 冒烟（`docker compose up --build`）及 DeepSeek `deepseek-chat`（`deepseek-flash`）30+2 题端到端 SSE 问答均已真机实测通过并存档；**尚未实测边界**为：`OpenAICompat` 远端向量接口（`/embeddings`）仍通过 `httpx.MockTransport` 验证，未接入商业远程 Embedding API 实连；无独立 GPU 推理与高并发线上流量压测，定位为本地/单机技术验证与回归门禁原型。
