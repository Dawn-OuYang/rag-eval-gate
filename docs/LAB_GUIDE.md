# `rag-eval-gate` 动手实验手册（LAB GUIDE）

> 给「Python 生疏 / 主要靠 vibecoding 起步」同学的 9 个 10 分钟微实验：每个实验只改或跑一小步，立刻看到输入、输出和源码因果关系，做完就能在面试里把每一行设计讲透。

在仓库根目录激活环境确认工具可用：

```powershell
# cd <你的 rag-eval-gate 仓库目录>
.venv\Scripts\rag-gate.exe --help
```

---

## Lab 1｜先跑一次全离线测试与 AST 结构守卫（5 分钟）

**目的**：理解为什么不启动大模型、不联网也能在几秒内验证整套引擎与代码纪律。

1. 在 PowerShell 运行：
   ```powershell
   $env:RAG_OFFLINE = "1"
   .venv\Scripts\python.exe -m pytest -q
   ```
2. 观察输出：所有单测、并发测试、门禁测试、证据包篡改测试与 AST 守卫在约 7 秒内全部通过。
3. 打开 [test_code_rules.py](../tests/test_code_rules.py)，重点看 7 个机械守卫：单文件 `<= 250` 行、单函数 `<= 55` 行、禁止 `async def` 与 `metaclass`、禁止内部继承、禁止导入 `langchain` 等黑盒框架、写盘强制 `newline="\n"`、以及 `.gitattributes` 锁定 `eol=lf`。

**思考题**：为什么禁止在 `src/` 里写 `async def`？（提示：FastAPI 遇上同步 SQLite/ONNX 时线程池行为，见 Lab 5。）

---

## Lab 2｜亲眼看懂 Markdown 标题感知切片与代码块保护（10 分钟）

**目的**：验证普通字符切片会把 `# Python 注释` 误当标题，而状态机切片不会。

1. 用 Python 单行命令跑切片函数（无需改文件）：
   ```powershell
   $py = @'
   from rag_eval_gate.chunker import split_markdown
   md = "# 主标题\n```python\n# 这行注释不是标题\nx = 1\n```\n正文段落。\n\n## 子标题\n内容。"
   for i, c in enumerate(split_markdown(md, "默认标题")):
       print(i, repr(c.heading_path), repr(c.text))
   '@
   $py | .venv\Scripts\python.exe -
   ```
2. 再检查真实 `data/rag.db` 里的相邻切块重叠（`CHUNK_SIZE=500, OVERLAP=80`）：
   ```powershell
   $py = @'
   import sqlite3
   conn = sqlite3.connect("data/rag.db")
   rows = conn.execute("SELECT ord, heading_path, text FROM chunks WHERE length(text)=500 LIMIT 3").fetchall()
   for ord_, hp, txt in rows:
       print(f"ord={ord_} heading={hp!r} len={len(txt)} head={txt[:35]!r} tail={txt[-35:]!r}")
   '@
   $py | .venv\Scripts\python.exe -
   ```

**检查点**：相邻 `ord` 且同 `heading_path` 的长节切片，前一块末尾 80 字等于后一块开头 80 字，保证跨窗关键词不被腰斩。

---

## Lab 3｜四档检索策略实战对比：BM25 vs Vector vs Hybrid vs Rerank（10 分钟）

**目的**：对比同一条口语化问题在 4 档策略下 Top-5 结果差异与延迟代价。

1. 先取消离线开关并指向本地模型缓存：
   ```powershell
   Remove-Item Env:RAG_OFFLINE -ErrorAction SilentlyContinue
   $env:FASTEMBED_CACHE_PATH = "$PWD\.cache\fastembed"
   ```
2. 连续跑两条代表性问题（关键词 vs 口语化改写）：
   ```powershell
   .venv\Scripts\rag-gate.exe search "CORS allow_headers" --strategy bm25 --top-k 3
   .venv\Scripts\rag-gate.exe search "网页端请求接口带了自定义请求头却读不到，跨域设置漏了哪个配置项？" --strategy bm25 --top-k 3
   .venv\Scripts\rag-gate.exe search "网页端请求接口带了自定义请求头却读不到，跨域设置漏了哪个配置项？" --strategy hybrid_rerank --top-k 3
   ```

**观察重点**：精确词题 BM25 又快又准；口语同义改写题单靠 BM25 容易掉出前 3，经 `Hybrid + Cross-Encoder` 精排后能拉回首位（追加 `--json` 参数可同时打印 `latency_ms` 耗时对比）。

---

## Lab 4｜验证 SQLite WAL、内容哈希与向量缓存 100% 命中（10 分钟）

**目的**：把「构建缓存不重复算」从口头概念变成可观测数字。

1. 对当前真实库重跑一次 BGE 建库：
   ```powershell
   $env:FASTEMBED_CACHE_PATH = "$PWD\.cache\fastembed"
   .venv\Scripts\rag-gate.exe index build --embed-backend bge
   ```
2. 观察输出 JSON 里的 `"cache_hits": 3093, "cache_misses": 0` 与 `index_sha256`。
3. 插入一条临时文档进测试库 `dist/lab4.db`，验证增量只算新增 chunk：
   ```powershell
   .venv\Scripts\rag-gate.exe --db dist/lab4.db init-db
   .venv\Scripts\rag-gate.exe --db dist/lab4.db ingest tests/fixtures/mini_corpus
   .venv\Scripts\rag-gate.exe --db dist/lab4.db index build --embed-backend lsa
   .venv\Scripts\rag-gate.exe --db dist/lab4.db index build --embed-backend lsa
   ```
   第一次 `cache_hits=0, cache_misses=8`；第二次立刻变成 `cache_hits=8, cache_misses=0`。实验完删掉临时库：`Remove-Item dist/lab4.db*`。

---

## Lab 5｜启动 FastAPI HTTP 服务与 SSE 流式问答（10 分钟）

**目的**：从浏览器与 `curl`/PowerShell 验证全接口、SSE 事件顺序与拒答行为。

1. 打开第一个终端启动服务（离线模式瞬启，或去掉 `RAG_OFFLINE` 跑真 BGE）：
   ```powershell
   $env:RAG_OFFLINE = "1"
   .venv\Scripts\rag-gate.exe --db dist/lab5.db init-db
   .venv\Scripts\rag-gate.exe --db dist/lab5.db ingest tests/fixtures/mini_corpus
   .venv\Scripts\rag-gate.exe --db dist/lab5.db serve --port 8010
   ```
2. 打开第二个终端依次调用健康检查、重建索引、检索、SSE 流式问答与域外拒答：
   ```powershell
   Invoke-RestMethod http://127.0.0.1:8010/api/v1/health
   Invoke-RestMethod -Method Post http://127.0.0.1:8010/api/v1/index/rebuild -ContentType "application/json" -Body '{}'
   curl.exe -N -X POST http://127.0.0.1:8010/api/v1/ask -H "Content-Type: application/json" -d '{\"query\":\"FastAPI 依赖注入 yield 清理\",\"stream\":true}'
   Invoke-RestMethod -Method Post http://127.0.0.1:8010/api/v1/ask -ContentType "application/json" -Body '{"query":"今天沪深300市盈率是多少","strategy":"bm25"}'
   ```
   观察 SSE 严格按 `event: hits` → 若干 `event: token` → `event: done` 输出；域外问题返回 `refused: true` 与固定话术，不硬编答案。

---

## Lab 6｜在 `dev_40.json` 上做拒答阈值敏感度实验（10 分钟）

**目的**：体会为什么阈值调优只能在 `dev_40`（验证集）上做，绝不能看 `bench_200` 调参。

1. 运行下方对比脚本，观察 `hybrid_rerank` 不同 `threshold` 下的 `refusal_accuracy` 与 `false_refusal_rate` 跷跷板关系：
   ```powershell
   $env:FASTEMBED_CACHE_PATH = "$PWD\.cache\fastembed"
   $py = @'
   from pathlib import Path
   from rag_eval_gate.bench import load_bench
   from rag_eval_gate.config import Settings
   from rag_eval_gate.index_cache import build_index
   from rag_eval_gate.retrieval import search

   cache = build_index(Path("data/rag.db"), Settings(root=Path.cwd(), db=Path("data/rag.db"), embed_backend="bge"), backend="bge")
   items = load_bench("data/eval/dev_40.json")
   sigs = [(it.answerable, search(cache, it.question, "hybrid_rerank", 5).refusal_signal) for it in items]
   for th in (0.05, 0.10, 0.15, 0.25, 0.50):
       ref_ok = sum(1 for ans, s in sigs if not ans and s < th) / sum(1 for ans, _ in sigs if not ans)
       false_ref = sum(1 for ans, s in sigs if ans and s < th) / sum(1 for ans, _ in sigs if ans)
       print(f"th={th:.2f} -> refusal_acc={ref_ok:.4f}, false_refusal={false_ref:.4f}")
   '@
   $py | .venv\Scripts\python.exe -
   ```
2. **注意**：先选更快策略或只观察前 8 题可缩短耗时；跑全 40 题约 3 分钟。记录为什么我们最终将 `REFUSAL_MIN_SCORE["hybrid_rerank"]` 选在 `0.15`。

---

## Lab 7｜体验三态发布门禁（PASS=0 / REJECT=10 / HOLD=20）（10 分钟）

**目的**：理解发布门禁为什么必须有第三态 `HOLD`（条件无效拦截），而不能只有 PASS/FAIL。

1. 在离线迷你夹具上分别触发 3 种状态码：
   ```powershell
   $env:RAG_OFFLINE = "1"
   .venv\Scripts\rag-gate.exe --db dist/lab7.db init-db
   .venv\Scripts\rag-gate.exe --db dist/lab7.db ingest tests/fixtures/mini_corpus
   # 1) PASS -> 退出码 0
   .venv\Scripts\rag-gate.exe --db dist/lab7.db eval run --strategy hybrid_rerank --policy tests/fixtures/policy_mini.yaml --out dist/lab7_pass
   "exit=" + $LASTEXITCODE
   # 2) 用空库触发 min_corpus_chunks 不足 -> HOLD (退出码 20)
   .venv\Scripts\rag-gate.exe --db dist/lab7_empty.db init-db
   .venv\Scripts\rag-gate.exe --db dist/lab7_empty.db eval run --strategy bm25 --policy tests/fixtures/policy_mini.yaml --out dist/lab7_hold
   "exit=" + $LASTEXITCODE
   ```
2. 打开两个目录新生成的 ZIP，比较里面的 `decision.json` 中的 `checks` 和 `reasons`。清理：`Remove-Item -Recurse -Force dist/lab7*`。

---

## Lab 8｜亲手篡改 1 个字节并触发证据包验签失败（30 / 31）（10 分钟）

**目的**：搞清楚「只改指标数字 vs 同步伪造清单哈希」分别会被哪一层校验抓出来。

1. 选任意一个刚生成的 `.zip` 证据包先验真：
   ```powershell
   .venv\Scripts\rag-gate.exe verify dist/lab7_pass/<你的文件名>.zip
   "exit=" + $LASTEXITCODE
   ```
   （若在前面清理了 `dist/lab7*`，可用 `dist/ablation/bundles/` 下的真实 ZIP 复制到 `dist/lab8.zip`。）
2. 复制一份用 Python 把 `metrics.json` 第一个字节改成 `X` 再写回，运行 `verify` 观察返回退出码 `30`（SHA 校验报错 `MISMATCH`）。
3. 思考：如果有人改完 `items.jsonl` 同时把 `manifest.json` 里的 sha256 也算好改掉，为什么还是过不了？（查看 [verify.py](../src/rag_eval_gate/verify.py) 的 `_recompute_check`：独立重算指标与门禁决定，不符返回 `31`。）

---

## Lab 9｜动手写一条属于你自己的小单测（10 分钟）

**目的**：摆脱「只看不写」，在教练指导下亲手给 `tests/` 添 1 个断言并跑绿。

推荐 3 个可立即动手的小测试练习（挑一个在 `tests/test_core.py` 末尾练手）：
1. **切块过短边界**：给 `split_markdown("# A\n短句。", "fallback")` 加一条断言，确认 `CHUNK_SIZE=500` 以内不会切出空块且保留完整 `heading_path`。
2. **路径越界防护**：测试 `local_path(Path("."), "../../Windows/System32")` 必定抛出 `ValueError`。
3. **空查询拒收**：测试 `search(cache, "   ", strategy="bm25", top_k=5)` 必定抛出 `ValueError`。

每次改完立刻执行：
```powershell
$env:RAG_OFFLINE = "1"
.venv\Scripts\python.exe -m pytest -q
```
