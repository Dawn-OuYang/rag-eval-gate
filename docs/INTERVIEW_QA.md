# `rag-eval-gate` 面试高频追问手册（INTERVIEW QA）

> 共 32 题，覆盖系统架构与并发、切块与混合检索、拒答标定与防泄漏、三态门禁与防篡改证据包、工程取舍与诚实边界。每条均附经脚本校验过的真实 `file:line` 代码依据（运行 `python scripts/check_doc_refs.py docs/INTERVIEW_QA.md` 可一键核实）。

---

## 一、系统架构、数据库与并发设计

### Q01：你的核心定位是什么？和普通「写了个 RAG 脚本」有什么本质区别？
`rag-eval-gate` 不是玩具问答脚本，而是面向工程落地的**本地优先混合检索 + 自动化回归发布门禁系统**：把「语料入库切片 → 内容哈希增量向量缓存 → BM25/Dense/RRF/Cross-Encoder 四档检索 → 防泄漏评测与三态门禁（`HOLD`/`REJECT`/`PASS`）→ 确定性防篡改 ZIP 证据包」串成同一套 CLI 与 HTTP API 流水线。门禁决策入口见 `src/rag_eval_gate/gate.py:69-89`，CLI 状态码映射见 `src/rag_eval_gate/cli_cmds.py:21`。

### Q02：为什么不用 LangChain 或 LlamaIndex，也不引入 ORM？
小团队或评测平台最怕黑盒框架升级断兼容、隐式 prompt 与回调栈难定位问题。本项目明确用纯标准库 + 极简轻量依赖手写全部检索、切块与控制台逻辑（后端 36 个小模块 + 零构建 12 个原生前端文件），并在 `tests/test_code_rules.py:74-86` 用 AST 守卫机械禁止导入 `langchain*`、`llama_index*`、`sqlalchemy` 等重框架；同时 `tests/test_code_rules.py:14-71` 强制限制全包（`rglob`）单文件 `<= 250` 行、单函数 `<= 55` 行、无多继承，保证团队新人能在一小时内通读每一行。

### Q03：SQLite 在多线程 Web 服务下容易报 `database is locked`，你们怎么解决的？
采用「三明治并发隔离」而不是盲目换外部数据库：
1. `init_db` 启用 `PRAGMA journal_mode=WAL`、`foreign_keys=ON`、`busy_timeout=5000`，允许读写并发，见 `src/rag_eval_gate/db.py:32-44`；
2. 进程内所有写事务统一经过 `write_tx`（持线程锁 `WRITE_LOCK` + `BEGIN IMMEDIATE` 立即锁，避免读写升级死锁），见 `src/rag_eval_gate/db.py:6,47-51`；
3. 检索查询根本不碰 SQLite 磁盘，全部直接读内存里的只读 `IndexCache` 快照，见 `src/rag_eval_gate/index_cache.py:17-25,80-83`。

### Q04：如果 `/api/v1/index/rebuild` 正在重建索引，同时有 8 个并发请求调 `/api/v1/search` 会怎样？
零锁等待、零半成品读取。`build_index` 先在一个 `BEGIN` 事务视图下读取完整 `chunks` 并计算全部向量，再通过 `vectors.setflags(write=False)` 把 NumPy 矩阵设为不可变并构建新的不可变 `@dataclass(frozen=True)` `IndexCache` 实例，最后由 `self.snapshot = snapshot` 原子替换引用，见 `src/rag_eval_gate/index_cache.py:28-46,63-78`。正在执行的搜索线程持有旧快照继续平滑算完；两个重建并发则通过 `rebuild_lock.acquire(blocking=False)` 立即返回 HTTP `409`，见 `src/rag_eval_gate/index_cache.py:64-65` 与 `src/rag_eval_gate/api.py:72-80`。并发压力由 `tests/test_guards_concurrency.py:25-46` 的 9 线程压测守卫验证。

### Q05：为什么 FastAPI 路由全部写成同步 `def`，甚至在 `tests/test_code_rules.py` 里禁止 `async def`？
因为本系统的核心计算（SQLite `sqlite3` 读写、NumPy 矩阵点乘、ONNX Runtime Cross-Encoder 推理）全部是同步阻塞 CPU/I/O 操作。若把路由写成 `async def`，它们会直接在主事件循环线程里执行并阻塞 `/api/v1/health` 与所有并发请求；写成普通 `def` 后，FastAPI/AnyIO 会自动将路由调度到工作线程池，事件循环保持畅通。这一约定已固化进 AST 守卫 `tests/test_code_rules.py:37-43`。

### Q06：在内存与锁的设计上，为什么评测接口 `/api/v1/eval/runs` 也要加非阻塞锁？
全量 200 题带 Cross-Encoder 精排在 CPU 上耗时十余分钟，且评测会往目录写包和写 `eval_runs` 表；若客户端超时重试连续触发两个长评测会把 16 核 CPU 彻底打满。因此在 `IndexManager` 上设置 `eval_lock.acquire(blocking=False)`，重复请求立刻返回 `409 eval_busy`，见 `src/rag_eval_gate/api.py:108-120` 与后台任务锁守卫 `src/rag_eval_gate/jobs.py:93-108`。

---

## 二、文档入库、切块、分词与四档混合检索

### Q07：Markdown 切块为什么不用固定字符窗口一刀切，而是专门写了个小状态机？
固定窗口切块极易把 `# Python 注释` 误认成一级标题，或者把同一段概念从中间切断后丢失上文语境。我们的 `sections()` 维护代码围栏 `fence` 状态（支持 `` ``` `` 与 `~~~`）以及标题层级栈，只在围栏之外识别 `^ {0,3}(#{1,6})\s+`，拼出完整 `heading_path`（如 `大章节 > 小节`），见 `src/rag_eval_gate/chunker.py:13-31`。长章节再按 `CHUNK_SIZE=500`、`OVERLAP=80` 滑动切分，见 `src/rag_eval_gate/chunker.py:34-46` 与 `src/rag_eval_gate/config.py:8-9`。

### Q08：只保存纯文本进索引，还是把标题路径也编进去？为什么？
切块本身保存纯正 `chunk.text` 供精确 `anchor in chunk.text` 判分，同时给索引和向量提供 `chunk.passage = heading_path + "\n" + text`，见 `src/rag_eval_gate/store.py:19-21`、`src/rag_eval_gate/ingest.py:31` 与 `src/rag_eval_gate/index_cache.py:33`。因为大量子节正文只有「将其设为 True 即可」，必须拼接父级 `heading_path` 后 BM25、BGE 向量和 Cross-Encoder 才能知道这段话在讲哪个 API 或配置项。

### Q09：中英文混排的技术文档为什么不依赖 `jieba`，你们的分词怎么做的？
技术文档充满驼峰/下划线标识符（如 `dependency_overrides`、`APIRouter`、`DOCKER-USER`）与中文概念词。我们采用极简零外部依赖正则分词 `[a-zA-Z0-9_]+|[\u3400-\u9fff]+`，英文/数字整词保留并小写，中文连续字按二元滑窗（2-gram bigram，单字保留）切分，见 `src/rag_eval_gate/textproc.py:5,17-24`。这样无词表维护负担，既能精确命中 `WSGIMiddleware`，又能容忍部分中文词缀变化；不足则是同义改写仍需靠向量语义补足。

### Q10：介绍一下 `Bm25Index` 的实现，以及边界空文档是怎么保护的？
`Bm25Index` 直接基于 NumPy 与倒排表 `postings` 实现标准 Okapi BM25（`k1=1.5, b=0.75`），IDF 采用 `log1p((N - df + 0.5)/(df + 0.5))` 平滑防负值，见 `src/rag_eval_gate/bm25.py:6-28`。当语料全空或所有文档分词结果为空时，`average` 可能为 0，在 `scores()` 里用 `avg = self.average or 1.0` 显式保护避免除零异常，见 `src/rag_eval_gate/bm25.py:23` 与单测 `tests/test_core.py:46-48`。

### Q11：向量缓存是怎么做到「二次构建 100% 命中，且改模型自动失效」的？
`embeddings` 表的主键是 `(text_sha, model_id)` 复合键，见 `src/rag_eval_gate/db.py:17-19`。`text_sha` 由 `sha256(heading_path + "\n" + text)` 算出（只要内容和路径没变，哪怕跨文档复用同一段落也会跨文档命中），`model_id` 在 `Bge` 固定为 `BAAI/bge-small-zh-v1.5`，在 `OpenAICompat` 绑定接口地址哈希与模型名，在 `Lsa` 绑定语料指纹与维度，见 `src/rag_eval_gate/embedders.py:43-44,67,95`。`embed_with_cache` 先一次性批查 SQLite 缓存，仅对 `missing` keys 按批大小 64 调模型计算并 `INSERT OR IGNORE`，最终转为 `<f4` float32 L2 归一化小端字节落盘，见 `src/rag_eval_gate/embed_cache.py:10-33`。

### Q12：为什么你们的混合检索使用 RRF（`k=60`）而不是直接把 BM25 分数和余弦相似度线性加权？
BM25 得分无固定上界（常见范围 `0 ~ 30+`），而 BGE 余弦相似度集中在 `0.4 ~ 0.85`，直接线性加权对归一化方式极其敏感，跨语料或改分词长度分布就会失灵。RRF 只依赖两路排名名次 `sum(1 / (60 + rank))`（见 `src/rag_eval_gate/retrieval.py:11-16`），天然尺度无关、无需调加权系数，还能在排名相同时按 `(-scores[key], chunks[key].chunk_id)` 做确定性打平，见 `src/rag_eval_gate/retrieval.py:19-22`。

### Q13：为什么已经用了 `Hybrid (BM25 + BGE)` 还要加一层 `Cross-Encoder` 精排？两阶段怎么配合？
Bi-Encoder（`bge-small-zh-v1.5`）将问题和段落分别独立编码成 512 维向量，速度很快但无法让问题字词与段落字词之间做逐 token 注意力交互，容易出现「关键词全沾边但语义没答中」（尤其是 `multi_point` 和 `paraphrase` 题）。因此第一阶段先由 Hybrid 召回 `RERANK_CANDIDATES = 20` 条候选，第二阶段再交由 `BAAI/bge-reranker-v2-m3-int8` 对 `(query, passage)` 成对联合编码重排，见 `src/rag_eval_gate/retrieval.py:61-71` 与 `src/rag_eval_gate/rerankers.py:19-42`。完整四档消融实测差异记录在实验报告中。

### Q14：Cross-Encoder 为什么只在后端写了一个 `RERANK_CANDIDATES = 20` 而不是全库重排或调更大？
我们在本地 16 核 CPU 上对 5 条查询 × 20 候选做过线程与耗时基准测试（`BgeReranker` 在默认 ONNX 线程下约 4.35 秒/问，200 题共 ~14.5 分钟），全库 3,093 块不可能过 Cross-Encoder。同时在 `dev_40.json` 验证集上实测候选截断从 K=10→15→20 时，Hybrid 上限召回从 `0.6562` 提升到 `0.8125`（K=15 与 K=20 一致）；保留 `K=20` 能在纯 CPU 可接受离线批测时间下为精排保留最大召回余量，见 `src/rag_eval_gate/config.py:7`。

---

## 三、拒答机制、阈值标定与防泄漏评测纪律

### Q15：什么是「四策略异构拒答信号」？为什么不能全用同一套数字阈值？
因为 4 档策略最后输出的打分尺度完全不在同一量纲上，我们在 `src/rag_eval_gate/retrieval.py:45-53,70-71` 分别归一化出可解释信号：
1. `bm25`：候选最高分 ÷ 查询词 `idf` 之和，落于约 `[0, 1+]`；
2. `vector` 与 `hybrid`：均采用向量空间最高余弦相似度（因为 RRF 分数恒受限于排名最高只有 `2/61 ≈ 0.0328`，不能反映语义相关度！）；
3. `hybrid_rerank`：Cross-Encoder 输出未归一 logit，经限幅保护后的 `sigmoid` 压缩进 `(0, 1)`，见 `src/rag_eval_gate/rerankers.py:41-42`（而离线 `Overlap` 后端直接返回 `[0,1]` 重合度，见 `src/rag_eval_gate/rerankers.py:15-16`）。四档各自对应独立阈值 `REFUSAL_MIN_SCORE`，见 `src/rag_eval_gate/config.py:10`。

### Q16：你们拒答阈值是怎么调出来的？有没有用测试集 `bench_200.json` 调参作弊？
绝对零偷看 `bench_200.json`。我们严格拆分了零重叠的 40 题校准集 `data/eval/dev_40.json`（12/12/8/8），在其上运行真 BGE + Reranker 观察 32 道可答题与 8 道域外题信号分布：`hybrid_rerank` 下全部 8 道域外拒答题信号不超过 `0.0847`，而可答题按升序第 17/32 位（上中位）高达 `0.9569`，据此定出 `REFUSAL_MIN_SCORE["hybrid_rerank"] = 0.15`（保留接近两倍安全余量同时压低误拒率）。两份数据集无重题由 `scripts/check_bench.py:39-43` 机械检验。

### Q17：如果 `hybrid_rerank` 在一次评测时返回了 `NaN` 或缺分数，系统是静默忽略还是报错？
绝不静默跳过。`retrieval.py:68-69` 显式校验 `len(logits) != len(ids) or not np.isfinite(logits).all()` 并抛异常，外层转为 `ServiceError(503)`；而在离线评测主循环 `_eval_one()` 中异常会被捕获并计入单题 `error` 字段，进而推高 `error_rate`，最终触发门禁 `REJECT`（因为策略规定 `error_rate_max: 0.0`），见 `src/rag_eval_gate/evaluator.py:39-67` 与 `src/rag_eval_gate/gate.py:40`。

### Q18：怎样证明评测集中「可答题」确实能从知识库找到精确依据，且题库没有泄漏进文档库？
两道机械校验把关：
1. 每道可答题必须携带至少 1 个（`multi_point` 至少 2 个）`(doc_id, anchor)`，`anchor` 长度 `>= 8` 且必须逐字出现在同一条切块 `chunk.text` 中，由 `src/rag_eval_gate/bench.py:24-42`、`src/rag_eval_gate/metrics.py:14-20` 与 `scripts/check_bench.py:27-33` 保证；
2. 专门提供泄漏扫描守卫 `find_question_leaks`（CLI 子命令 `rag-gate guard leak`），扫描题目原文是否被意外写进 `chunk.text` 或 `chunk.passage`，见 `src/rag_eval_gate/guards.py:1-10` 与 `scripts/check_bench.py:35-37`。

### Q19：面对多点问题（`multi_point`）的 `recall@5` 和 `mrr@5` 是按二值计算还是按子点得分？
`recall_at_5` 按覆盖比例连续记分，防止答对一半也给满分：`len(命中的 gold 数) / len(gold)`；`rr_at_5` 取首次命中任意金标块的倒数排名 `1 / min(hits_ranks)`；最终整集 `recall_at_5` 与 `mrr_at_5` 只在 `answerable=true` 题目上求平均，而 `refusal_accuracy` 仅在 `refusal` 题上统计，`false_refusal_rate` 则单独监控 `answerable=true` 中被误拒的比例，避免「全拒答也能刷高某一项」的假繁荣，见 `src/rag_eval_gate/metrics.py:13-30,61-78`。

---

## 四、三态发布门禁与防篡改证据包

### Q20：为什么发布门禁不是 PASS/FAIL 二元状态，而是设计成 `HOLD → REJECT → PASS` 三态？
工程上最危险的是把「测不准、前提破损」误判成「模型通过或模型回退」。如果评测集被调包（`dataset_sha256` 不符）、基线跑自另一版评测集、语料库缺斤少两（`chunk_count < min_corpus_chunks`）或策略要求干净工作区却存在未提交修改（`require_clean_git: true`），此时任何指标高低都没有意义。因此 `gate.decide()` 优先检查 4 条前置有效性条件，命中即立刻返回 `HOLD`（退出码 `20`），不再混报指标 fail，见 `src/rag_eval_gate/gate.py:9-32,69-79`。

### Q21：相对基线回归检查为什么写 `round((base - cur) / base, 9) <= tol` 而不是直接比浮点差？
为了同时防「绝对微跌」与「IEEE 754 浮点表达毛刺」。例如当基线为 `1.0`、本次为 `0.980`、容忍度 `max_regression_rate=0.02` 时，`1.0 - 0.98` 在二进制浮点下可能变成 `0.020000000000000018 > 0.02` 引发误拒。通过 `round(..., 9)` 消除浮点尾差，我们严格实现了「降幅 `<= 0.02` 判 PASS、`> 0.02` 判 REJECT」，并由边界用例 `tests/test_gate_bundle.py:67-72`（`0.981/0.980` vs `0.979`）精准锁定。

### Q22：如何让同一数据跑两次打出来的 ZIP 证据包里核心文件字节级完全一致？
我们显式隔离了「确定性产物」和「运行元信息」：
1. `items.jsonl` 按 `qid` 升序排列，使用 `json.dumps(..., sort_keys=True, ensure_ascii=False, separators=(",", ":"))`，所有浮点固定 `round(..., 6)` 且剔除易抖动的毫秒耗时与 `run_id`，见 `src/rag_eval_gate/bundle.py:19-26`、`src/rag_eval_gate/metrics.py:4-5,31-46`；
2. `decision.json` 与 `metrics.json` 也全部剔除时间戳，`policy.yaml` 按 `sort_keys=True` 规范化输出，见 `src/rag_eval_gate/policy.py:52-53`；
3. 写入 ZIP 时文件列表排序且固定 `ZipInfo.date_time = (1980, 1, 1, 0, 0, 0)`，见 `src/rag_eval_gate/bundle.py:12,83-88`。`tests/test_gate_bundle.py:84-97` 连续两次运行并比对内部文件 SHA-256。

### Q23：你们的 `verify` 验签机制能防哪些篡改？为什么 `30` 和 `31` 要分两个退出码？
`verify_bundle()` 提供两级强校验：
1. **文件完整层（退出码 `30`）**：校验 7 个必需文件无缺失、无私塞多余文件（`EXTRA`），且每个文件字节 SHA-256 与 `manifest.json` 逐一相等，见 `src/rag_eval_gate/verify.py:25-46`。`tests/test_gate_bundle.py:100-133` 验证对这 8 个文件任意翻转 1 个字节或塞入额外文件必返 `30`。
2. **语义自洽层（退出码 `31`）**：防止伪造者同时篡改 `items.jsonl` 和 `manifest.json` 里的哈希。`verify_bundle` 从 `items.jsonl` 独立调用 `compute_metrics()` 重算 `metrics.json`，并用证据包内锁定的 `policy.yaml` + `index_manifest.json` 重新执行 `gate.decide()` 核对 `decision.json`，不符即报 `RECOMPUTE_MISMATCH` 返 `31`，见 `src/rag_eval_gate/verify.py:49-70,85-87` 与 `tests/test_gate_bundle.py:135-147`。

### Q24：如果在离线 / 无 Git 的 Docker 容器里运行评测，`gitinfo.py` 会崩溃吗？
不会。`git_state()` 捕获 `OSError` 或非零返回码后统一降级为 `("unknown", True)`，见 `src/rag_eval_gate/gitinfo.py:5-20` 与 `tests/test_guards_concurrency.py:49-53`。如果在洁净度要求严格策略下（`require_clean_git: true`）跑在没有 `.git` 的环境，会安全触发 `HOLD` 而不是错误放行 `PASS`。

---

## 五、API 契约、可移植性、工程边界与诚实说明

### Q25：REST API 的路径安全检查与错误规范是如何统一的？
涉及读取或写出的任何路径入参（`documents.source_path`、`eval/runs.policy_path`、`eval/runs.out_dir`）统一先通过 `local_path()` 执行 `resolve()` 并检查 `is_relative_to(root)`，同时在 `ingest_text` 中禁止绝对路径、`drive:` 与 `..` 部件，越界立刻抛 `ValueError` 并由全局处理器映射为统一体 `{"error":{"code":"bad_request","message":"..."}}`（HTTP 400），业务异常则统一经 `ServiceError` 映射为 403/404/409/413/415/422/503，见 `src/rag_eval_gate/config.py:48-52`、`src/rag_eval_gate/ingest.py:12-14`、`src/rag_eval_gate/api.py:24-31` 与 `tests/test_api.py:34-35,97`。

### Q26：回答生成链路为什么兼顾「确定性抽取」和「可选环境变量 LLM」，如何防止大模型幻觉与密钥泄漏？
为了同时守住**基准评测无外部成本/零随机抖动**和**产品控制台可读流式回答**两个目标，系统在 `answer.py` 实现严格的模式决策链（`decide_mode`）：
1. 检索判定拒答时零调用 LLM，直接输出固定句 `REFUSAL_TEXT`（`src/rag_eval_gate/answer.py:8,24-34`）；
2. 未配置 `RAG_LLM_BASE_URL`/`RAG_LLM_API_KEY`/`RAG_LLM_MODEL`、处于 `RAG_OFFLINE=1`、选定抽取模式或首增量前出错时，自动回退 v1 `compose_answer`（`src/rag_eval_gate/config.py:59-64`、`src/rag_eval_gate/answer.py:11-17,71-77`）；
3. 启用 LLM 时按 `hits -> meta -> token* -> done | error` 流式输出（`src/rag_eval_gate/answer.py:104-141`），经 `extract_citations` 只认有效 `[n]` 引用、若生成以固定拒答句开头则强制转为 `refusal_source="llm"`（`src/rag_eval_gate/llm.py:31-40`、`src/rag_eval_gate/answer.py:37-41`），且 Key 仅由服务端环境变量读取、不经前端传参或响应回显；真实 DeepSeek `deepseek-chat`（`deepseek-flash`）30+2 题端到端实测中实现了 `5/5` 域外零调 LLM、`20/20` 合法 `[n]` 引用接地以及 `5` 次上游超时波动无缝退回抽取模式。

### Q27：`OpenAICompat` 向量接口支持哪些特性？在无网络环境下怎么测试？
`OpenAICompat` 读取 `RAG_OPENAI_BASE_URL`、`RAG_OPENAI_MODEL`、`RAG_OPENAI_API_KEY`，向 `/embeddings` 发 POST 并按返回 `data[*].index` 重排校验完整性后再走同一 `normalized()` 归一化，见 `src/rag_eval_gate/embedders.py:91-114`。在无真实外部 key 时，我们不跳测、不空喊通过，而是在构造器留好 `transport` 注入位，用 `httpx.MockTransport` 测试乱序响应重排、L2 归一化和 `RAG_OFFLINE=1` 禁网守卫，见 `tests/test_core.py:86-106`；同时明确声明该向量嵌入路径尚未接商业远程 Embedding Key 实测。

### Q28：如果公司想不依赖本地 ONNX，或者在极简无模型 CI 上跑回归测试，怎么做？
`RAG_OFFLINE=1` 开关会一键把系统切成「确定性 SVD `Lsa` + `Overlap` 精排 + 禁止外部网络请求」，见 `src/rag_eval_gate/config.py:44-45`、`src/rag_eval_gate/embedders.py:26-63,124-128` 与 `src/rag_eval_gate/rerankers.py:8-16,49-51`。全部 `68` 个离线测试（默认跳过 `1` 条按需 `-m live` 触发的真实 LLM 实测，整体覆盖率 `94.07%`）能在无任何模型权重下载条件下完成全量验收；切换到线上模式则自动切回 `BAAI/bge-small-zh-v1.5` 与 `BAAI/bge-reranker-v2-m3-int8`。

### Q29：开源语料和评测集是怎么避免「数据版权纠纷」与「版本号漂移」的？
`data/corpus/sources.yaml` 显式锁定 `fastapi/fastapi` `0.115.12`（MIT）和 `yeasy/docker_practice` 精确 commit SHA `c462da83f8b8da2f63fe349c5950f1e039ce2a53`，由 `scripts/build_corpus.py:37-101` 下载过滤后生成每篇原始哈希清单 `MANIFEST.json` 与 `NOTICE.md`，原始内容 `.gitignore` 不进 Git；`policies/default.yaml` 又把评测集文件原始 SHA-256 焊死，任何改动立刻引发门禁 `HOLD`，见 `src/rag_eval_gate/evaluator.py:100,117`。

### Q30：BGE / Cross-Encoder 在不同操作系统或 GPU/CPU 间能保证完全同浮点比特吗？
不能强行吹「跨机器跨架构 bit-level 一致」。ONNX Runtime 在不同 CPU 指令集（AVX2 vs AVX512 vs ARM）下浮点累加顺序可能出现 `1e-6` 级微差，因此本项目实事求是将可复现边界界定为：**同机同模型下确定性** + **离线 `Lsa`/`Overlap` 与 evidence ZIP 序列化全平台字节确定性**。这一诚实边界清晰写入了 `README.md` 与 `EXPERIMENTS.md`。

### Q31：Docker 容器化交付是如何实机验证及防止密钥打进镜像层的？
已在 WSL2 Ubuntu-24.04（Docker `29.10.1` + Docker Compose `v5.8.1`）实测通过 `docker compose up --build`：`Dockerfile` 搭配 `.dockerignore` 在物理层面屏蔽 `.env*` 与 `.cache`/数据库进入构建上下文，运行时仅通过 `env_file`（`required: false`）透传 `.env`（`.env.example` 提供模板）。容器 `--preload` `6.92 s` 加载 `3,093` 切块就绪，`/api/v1/health`、`/api/v1/search`、`POST /api/v1/ask`（DeepSeek SSE 流式 4 引用）全部 HTTP `200`；随后实跑 `docker inspect`、`docker history --no-trunc` 与容器内 `find /app -name '.env*'` 验证镜像与仓库均实现零密钥泄露，完整实证见 `docs/EXPERIMENTS.md`。

### Q32：这个项目如果再往下做一步工程演进，你认为最先该补什么能力？
按投入产出比排序最值得补三件事：
1. **Cross-Encoder 并发批量推理 / GPU ORT / 模型常驻**：当前在 `rerankers.py:49-57` 已落地 Web 进程级模型单例预热，但全量 200 题 × 20 候选仍偏 CPU 串行；生产 CI 若频繁跑可引入 GPU `CUDAExecutionProvider` 或批量静态 padding 提速 5–10 倍；
2. **结构化父子块回溯与表格感知切分**：目前 `chunker.py:34-42` 对长节按字符定长切分，若遇到跨 500 字大型 Markdown 表格可能被截断；增加表头续写或「小块索引、整节召回」能进一步提高复杂表格题命中；
3. **基于历史 `eval_runs` 的多轮趋势观测面板**：SQLite 里已持久化每次评测的 `metrics_json`、`index_sha256`、`git_commit`（见 `src/rag_eval_gate/store.py:46-53`），看板目前支持同条件分组消融与单题诊断，后续可再扩展跨版本回归趋势折线。
