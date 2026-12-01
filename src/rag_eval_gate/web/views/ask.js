// 智能问答页：流式 SSE、引用定位、上下片段翻看、域外拒答与中断回退。
import { errorCode, getChunk } from "../api.js";
import { streamAsk } from "../sse.js";
import { badge, banner, btn, emptyState, fmtMs, h, isNum, mount, skeleton } from "../dom.js";
import { M, STRATEGIES, errText, strategyShort } from "../messages.js";

const CITE_TOKEN_RE = /(\[(?:[1-9]\d*|[0-9a-f]{16})\])/g;
const NUM_CITE_RE = /^\[([1-9]\d*)\]$/;
const HEX_CITE_RE = /^\[([0-9a-f]{16})\]$/;
const MAX_LEN = 500;
const BLOCKED_STATES = new Set(["unloaded", "loading", "failed"]);

export function renderView(root, initialCtx) {
  let ctx = initialCtx;
  let controller = null;
  let rafId = null;
  let tickTimer = null;
  let activeCiteId = null;
  // expanded：{ hostId: 承载展开内容的证据卡 chunk_id, chunk: 当前展示的片段（可能是相邻片段） }
  let expanded = null;
  let lastQuery = "";
  let currentStrategy = "hybrid_rerank";
  let askedStrategy = currentStrategy;
  let answerMode = "auto";
  let phase = "idle"; // idle | retrieving | streaming | done | stopped | error
  let startedAt = 0;
  let hits = [];
  let meta = null;
  let doneData = null;
  let errCodeStr = null;
  let rawAnswer = "";
  let pendingText = "";

  const strategySelect = h("select", { id: "ask-strategy" },
    STRATEGIES.map((st) => h("option", { value: st.id }, st.label)));
  strategySelect.value = currentStrategy;
  strategySelect.addEventListener("change", () => { currentStrategy = strategySelect.value; });

  const modeAutoBtn = btn(M.ask.modeAuto, () => setAnswerMode("auto"));
  const modeExtBtn = btn(M.ask.modeExtractive, () => setAnswerMode("extractive"));
  const modeSwitch = h("div", { class: "seg", role: "group", "aria-label": M.ask.answerModeLabel }, modeAutoBtn, modeExtBtn);

  const toolbar = h("div", { class: "ask-toolbar" },
    h("label", { class: "row-gap", for: "ask-strategy" }, h("span", { class: "muted txt-md" }, M.ask.strategyLabel), strategySelect),
    modeSwitch);

  const answerScroll = h("div", { class: "answer-scroll" });
  const evidenceHead = h("div", { class: "evidence-head" });
  const evidenceScroll = h("div", { class: "evidence-scroll" });
  // 流式内容不逐字播报，只在关键节点播报一次。
  const liveRegion = h("div", { class: "sr-only", role: "status", "aria-live": "polite" });

  const textarea = h("textarea", {
    id: "ask-input",
    maxlength: MAX_LEN,
    rows: 2,
    placeholder: M.ask.placeholder,
    "aria-label": M.ask.inputLabel,
  });
  const countEl = h("span", { class: "char-count mono", "aria-hidden": "true" }, `0/${MAX_LEN}`);
  const actionWrap = h("div", { class: "row-gap" });
  const hintWrap = h("div", { class: "composer-hint" });

  const composer = h("div", { class: "composer" },
    hintWrap,
    textarea,
    h("div", { class: "composer-foot" }, countEl, actionWrap));

  const shell = h("section", { class: "ask-shell" },
    h("div", { class: "ask-left" }, toolbar, answerScroll, composer),
    h("aside", { class: "ask-right", "aria-label": M.ask.evidenceTitle }, evidenceHead, evidenceScroll),
    liveRegion);

  mount(root, shell);

  function announce(text) {
    liveRegion.textContent = "";
    if (text) requestAnimationFrame(() => { liveRegion.textContent = text; });
  }

  function setAnswerMode(m) {
    answerMode = m;
    syncToolbar();
  }

  function syncToolbar() {
    const llmEnabled = Boolean(ctx.status && ctx.status.llm && ctx.status.llm.enabled);
    modeSwitch.hidden = !llmEnabled;
    modeAutoBtn.setAttribute("aria-pressed", String(answerMode === "auto"));
    modeExtBtn.setAttribute("aria-pressed", String(answerMode === "extractive"));
  }

  function indexState() {
    const info = ctx.status && ctx.status.kbs && ctx.status.kbs[ctx.kb];
    return info ? info.index_state : "unloaded";
  }

  function isBusy() {
    return phase === "retrieving" || phase === "streaming";
  }

  // 只在派生状态变化时重建提示与按钮，避免状态轮询把键盘焦点从“发送”上挤掉。
  let composerKey = null;
  function syncComposer() {
    const len = textarea.value.length;
    countEl.textContent = `${len}/${MAX_LEN}`;
    countEl.classList.toggle("is-near", len >= MAX_LEN - 50);
    const st = indexState();
    const blocked = BLOCKED_STATES.has(st);
    const key = `${st}|${isBusy()}|${Boolean(textarea.value.trim())}`;
    if (key === composerKey) return;
    composerKey = key;
    mount(hintWrap);
    if (blocked) {
      hintWrap.appendChild(banner("warn", M.ask.notReadyHint(M.indexState[st] || st),
        st !== "loading" ? btn(M.ask.loadIndex, () => ctx.triggerRebuild(ctx.kb), { kind: "btn-sm" }) : null));
    } else if (st === "stale") {
      hintWrap.appendChild(banner("muted", M.ask.staleHint));
    }
    const sendBtn = btn(M.ask.send, () => submitQuery(textarea.value), {
      kind: "btn-primary",
      disabled: isBusy() || blocked || !textarea.value.trim(),
    });
    const stopBtn = isBusy() ? btn(M.ask.stop, stopStream, { kind: "btn-danger" }) : null;
    mount(actionWrap, stopBtn, sendBtn);
  }

  function resolveCite(token) {
    const nm = NUM_CITE_RE.exec(token);
    if (nm) {
      const hit = hits[Number(nm[1]) - 1];
      return hit ? hit : null;
    }
    const hm = HEX_CITE_RE.exec(token);
    if (hm) return hits.find((item) => item.chunk_id === hm[1]) || null;
    return null;
  }

  function renderRichAnswer(text, showCursor) {
    const frag = document.createDocumentFragment();
    for (const part of String(text || "").split(CITE_TOKEN_RE)) {
      if (!part) continue;
      const hit = resolveCite(part);
      if (hit) {
        frag.appendChild(h("button", {
          type: "button",
          class: "cite-btn" + (activeCiteId === hit.chunk_id ? " is-active" : ""),
          dataset: { cid: hit.chunk_id },
          "aria-label": M.ask.citeLabel(hit.rank),
          onclick: () => focusEvidenceCard(hit.chunk_id),
        }, part));
      } else {
        frag.appendChild(document.createTextNode(part));
      }
    }
    if (showCursor) frag.appendChild(h("span", { class: "cursor", "aria-hidden": "true" }));
    return frag;
  }

  function scrollCardIntoView(chunkId) {
    const card = evidenceScroll.querySelector(`[data-cid="${chunkId}"]`);
    if (card) card.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  // 点引用角标或“查看前后文”：高亮该卡、滚入视野并拉取全文。
  async function focusEvidenceCard(chunkId) {
    activeCiteId = chunkId;
    renderEvidence();
    // 只切换角标高亮，不重绘回答区，保住当前焦点。
    answerScroll.querySelectorAll(".cite-btn").forEach((b) => b.classList.toggle("is-active", b.dataset.cid === chunkId));
    scrollCardIntoView(chunkId);
    try {
      const chunk = await getChunk(chunkId, ctx.kb);
      if (activeCiteId !== chunkId) return;
      expanded = { hostId: chunkId, chunk };
      renderEvidence();
      scrollCardIntoView(chunkId);
    } catch (_err) {
      ctx.showToast(M.ask.staleChunkError);
    }
  }

  // 相邻片段不在 hits 里，仍展示在发起翻看的那张卡内。
  async function loadNeighbor(hostId, chunkId) {
    try {
      const chunk = await getChunk(chunkId, ctx.kb);
      expanded = { hostId, chunk };
      renderEvidence();
    } catch (_err) {
      ctx.showToast(M.ask.staleChunkError);
    }
  }

  function renderHitCard(hit) {
    const isAct = activeCiteId === hit.chunk_id;
    const exp = expanded && expanded.hostId === hit.chunk_id ? expanded.chunk : null;
    const isNeighbor = Boolean(exp && exp.chunk_id !== hit.chunk_id);
    const detailBtn = btn(exp ? M.ask.collapseChunk : M.ask.expandChunk, () => {
      if (exp) { expanded = null; renderEvidence(); } else focusEvidenceCard(hit.chunk_id);
    }, { kind: "btn-sm btn-ghost" });
    detailBtn.setAttribute("aria-expanded", String(Boolean(exp)));
    detailBtn.dataset.fk = hit.chunk_id + ":detail";
    const prevBtn = exp && exp.prev_id ? btn(M.ask.prevChunk, () => loadNeighbor(hit.chunk_id, exp.prev_id), { kind: "btn-sm btn-ghost" }) : null;
    const nextBtn = exp && exp.next_id ? btn(M.ask.nextChunk, () => loadNeighbor(hit.chunk_id, exp.next_id), { kind: "btn-sm btn-ghost" }) : null;
    if (prevBtn) prevBtn.dataset.fk = hit.chunk_id + ":prev";
    if (nextBtn) nextBtn.dataset.fk = hit.chunk_id + ":next";

    return h("article", {
      class: "hit-card" + (isAct ? " is-active" : "") + (exp ? " is-expanded" : ""),
      dataset: { cid: hit.chunk_id },
    },
    h("div", { class: "hit-head" },
      h("span", { class: "hit-rank mono" }, `[${hit.rank}]`),
      h("span", { class: "hit-title", title: hit.doc_title || hit.doc_id }, hit.doc_title || hit.doc_id),
      h("span", { class: "hit-score mono" }, M.ask.score(isNum(hit.score) ? hit.score.toFixed(4) : M.common.dash))),
    h("div", { class: "hit-path", title: hit.heading_path || "" }, hit.heading_path || ""),
    isNeighbor ? h("div", { class: "hit-neighbor-note" }, M.ask.neighborNote(exp.heading_path || exp.chunk_id)) : null,
    h("p", { class: "hit-snippet" + (exp ? " is-full" : "") }, exp ? exp.text : hit.snippet),
    h("div", { class: "hit-foot" },
      h("span", { class: "mono muted txt-xs" }, exp ? exp.chunk_id : hit.chunk_id),
      h("div", { class: "row-gap gap-4" },
        prevBtn, nextBtn, detailBtn)));
  }

  // 重绘证据栏后把焦点还给同一个按钮（按 data-fk 匹配），键盘翻看前后文不丢焦点。
  function mountEvidence(...nodes) {
    const active = document.activeElement;
    const fk = active && evidenceScroll.contains(active) && active.dataset ? active.dataset.fk : null;
    mount(evidenceScroll, ...nodes);
    if (!fk) return;
    const target = evidenceScroll.querySelector(`[data-fk="${fk}"]`);
    if (target) target.focus({ preventScroll: true });
  }

  let lowRelOpen = false;
  function renderEvidence() {
    mount(evidenceHead,
      h("div", { class: "evidence-head-main" },
        h("span", { class: "eyebrow" }, M.ask.marginaliaEyebrow),
        h("span", {}, hits.length ? M.ask.evidenceCount(hits.length) : M.ask.evidenceTitle)),
      askedStrategy && hits.length ? badge("muted", strategyShort(askedStrategy)) : null);
    if (phase === "retrieving" && !hits.length) {
      mount(evidenceScroll, h("div", { class: "hit-card" }, skeleton(3)), h("div", { class: "hit-card" }, skeleton(3)));
      return;
    }
    if (!hits.length) {
      mount(evidenceScroll, emptyState(M.ask.evidenceEmpty));
      return;
    }
    if (meta && meta.refused && meta.refusal_source === "retrieval") {
      const det = h("details", { class: "lowrel", open: lowRelOpen },
        h("summary", {}, M.ask.lowRelSummary),
        h("div", { class: "evidence-list" }, hits.map(renderHitCard)));
      det.addEventListener("toggle", () => { lowRelOpen = det.open; });
      mountEvidence(det);
      return;
    }
    mountEvidence(h("div", { class: "evidence-list" }, hits.map(renderHitCard)));
  }

  // 空闲页只依赖“当前库 + 是否有文档”，轮询时没变化就不重绘，避免示例按钮丢焦点。
  let lastIdleKey = null;
  function idleKey() {
    const info = ctx.status && ctx.status.kbs && ctx.status.kbs[ctx.kb];
    return `${ctx.kb}|${info ? info.doc_count === 0 : "?"}`;
  }

  function renderIdle() {
    lastIdleKey = idleKey();
    const info = ctx.status && ctx.status.kbs && ctx.status.kbs[ctx.kb];
    if (ctx.kb === "playground" && info && info.doc_count === 0) {
      mount(answerScroll, emptyState(M.ask.playgroundEmpty,
        btn(M.ask.goUpload, () => ctx.navigate("#/docs?kb=playground"), { kind: "btn-primary" })));
      return;
    }
    const isBench = ctx.kb === "benchmark";
    const items = isBench ? M.ask.benchmarkExamples : [M.ask.playgroundOodExample];
    const oodIndex = items.length - 1;
    mount(answerScroll, h("div", { class: "idle" },
      h("div", { class: "eyebrow" }, M.ask.essayEyebrow),
      h("p", { class: "idle-intro" }, isBench ? M.ask.benchmarkIntro : M.ask.playgroundIntro),
      h("div", { class: "example-list" },
        items.map((q, i) => h("button", {
          type: "button",
          class: "example-btn",
          onclick: () => { textarea.value = q; syncComposer(); submitQuery(q); },
        }, h("span", { class: "example-num" }, String(i + 1).padStart(2, "0")),
        h("span", { class: "example-q" }, q),
        i === oodIndex ? h("span", { class: "example-tag" }, M.ask.oodTag) : null)))));
  }

  function errorActions(code) {
    if (code === "index_unloaded") return [btn(M.ask.loadIndex, () => ctx.triggerRebuild(ctx.kb), { kind: "btn-sm" })];
    const acts = [btn(M.common.retry, () => submitQuery(lastQuery), { kind: "btn-sm" })];
    const llmOn = Boolean(ctx.status && ctx.status.llm && ctx.status.llm.enabled);
    if (code === "llm_stream_interrupted" && llmOn && answerMode !== "extractive") {
      acts.push(btn(M.ask.switchExtractive, () => { setAnswerMode("extractive"); submitQuery(lastQuery); }, { kind: "btn-sm" }));
    }
    return acts;
  }

  function refusalCard(note) {
    return h("div", { class: "refusal-card" },
      h("span", { class: "refusal-icon", "aria-hidden": "true" }, "⊘"),
      h("div", {},
        h("p", { class: "refusal-main" }, M.ask.refusalText),
        h("p", { class: "m-0" }, note)));
  }

  function metaLine() {
    const parts = [strategyShort(askedStrategy)];
    if (meta && meta.model) parts.push(meta.model);
    else if (doneData.mode === "extractive") parts.push(M.mode.extractive);
    return h("div", { class: "meta-line" },
      M.ask.metaBar(fmtMs(meta ? meta.retrieve_ms : null), fmtMs(doneData.gen_ms), parts.join(" · ")));
  }

  function renderAnswer() {
    if (phase === "idle") { renderIdle(); return; }
    const nodes = [
      h("div", { class: "eyebrow" }, M.ask.queryEyebrow),
      h("h2", { class: "q-heading" }, lastQuery),
    ];

    if (phase === "retrieving") {
      const sec = ((performance.now() - startedAt) / 1000).toFixed(1);
      nodes.push(h("p", { class: "loading" }, h("span", { class: "spinner", "aria-hidden": "true" }), M.ask.retrieving(sec)));
      mount(answerScroll, nodes);
      return;
    }

    if (meta && meta.fallback_reason === "llm_unavailable") nodes.push(banner("muted", M.ask.fallbackUnavailable));

    const isRetrievalRefusal = meta && meta.refused && meta.refusal_source === "retrieval";
    const isLlmRefusal = doneData && doneData.refused && doneData.refusal_source === "llm";

    if (isRetrievalRefusal) {
      nodes.push(refusalCard(M.ask.retrievalRefusalMeta(Number(meta.refusal_signal).toFixed(4), Number(meta.threshold).toFixed(2))));
    } else if (isLlmRefusal) {
      nodes.push(refusalCard(M.ask.llmRefusalNote));
    } else {
      if (doneData && doneData.grounded === false) nodes.push(banner("warn", M.ask.noAnswerWarn));
      if (rawAnswer) {
        nodes.push(h("div", { class: "answer-body" }, renderRichAnswer(rawAnswer, phase === "streaming")));
      } else if (phase === "streaming") {
        nodes.push(h("p", { class: "loading" }, h("span", { class: "spinner", "aria-hidden": "true" }), M.ask.generating));
      }
    }

    if (phase === "stopped") {
      nodes.push(banner("muted", M.ask.stoppedLabel,
        btn(M.ask.regenerate, () => submitQuery(lastQuery), { kind: "btn-sm" })));
    } else if (phase === "error") {
      const code = errCodeStr || "stream_error";
      nodes.push(banner("error", errText(code), ...errorActions(code)));
    }

    if (doneData) nodes.push(metaLine());

    // 用户停在底部附近时，流式输出自动跟随；用户往上翻看时不打扰。
    const nearBottom = answerScroll.scrollHeight - answerScroll.scrollTop - answerScroll.clientHeight < 48;
    mount(answerScroll, nodes);
    if (phase === "streaming" && nearBottom) answerScroll.scrollTop = answerScroll.scrollHeight;
  }

  function flushPending() {
    rafId = null;
    if (!pendingText) return;
    rawAnswer += pendingText;
    pendingText = "";
    renderAnswer();
  }

  function stopTimers() {
    clearInterval(tickTimer);
    tickTimer = null;
    if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
  }

  function resetToIdle() {
    stopTimers();
    if (controller) { controller.abort(); controller = null; }
    phase = "idle";
    hits = [];
    meta = null;
    doneData = null;
    rawAnswer = "";
    pendingText = "";
    activeCiteId = null;
    expanded = null;
    lowRelOpen = false;
  }

  function stopStream() {
    stopTimers();
    rawAnswer += pendingText;
    pendingText = "";
    if (controller) { controller.abort(); controller = null; }
    // 检索阶段停止：回到空闲，输入框里的问题保留。
    if (phase === "retrieving" && !rawAnswer) resetToIdle();
    else if (isBusy()) phase = "stopped";
    syncComposer();
    renderAnswer();
    renderEvidence();
    textarea.focus();
  }

  function finishWith(nextPhase) {
    stopTimers();
    rawAnswer += pendingText;
    pendingText = "";
    phase = nextPhase;
    syncComposer();
    renderAnswer();
    renderEvidence();
  }

  async function submitQuery(text) {
    const q = (text || "").trim();
    if (!q) return;
    if (BLOCKED_STATES.has(indexState())) { textarea.focus(); return; }
    resetToIdle();
    const ctl = new AbortController();
    controller = ctl;

    lastQuery = q;
    askedStrategy = currentStrategy;
    phase = "retrieving";
    startedAt = performance.now();
    errCodeStr = null;

    syncComposer();
    renderAnswer();
    renderEvidence();
    announce(M.ask.retrievingAnnounce);
    tickTimer = setInterval(() => { if (phase === "retrieving") renderAnswer(); }, 200);

    try {
      await streamAsk(
        { query: q, strategy: askedStrategy, top_k: 5, kb: ctx.kb, answer_mode: answerMode },
        {
          hits(data) {
            hits = Array.isArray(data) ? data : [];
            renderEvidence();
          },
          meta(data) {
            clearInterval(tickTimer);
            meta = data;
            phase = "streaming";
            renderAnswer();
            renderEvidence();
          },
          token(data) {
            if (!data || !data.text) return;
            pendingText += data.text;
            if (!rafId) rafId = requestAnimationFrame(flushPending);
          },
          done(data) {
            doneData = data;
            if (data && data.refused && data.refusal_source === "llm") { rawAnswer = M.ask.refusalText; pendingText = ""; }
            finishWith("done");
            announce(data && data.refused ? M.ask.refusedAnnounce : M.ask.doneAnnounce);
          },
          error(data) {
            errCodeStr = (data && data.code) || "stream_error";
            finishWith("error");
          },
        },
        ctl.signal
      );
    } catch (err) {
      if (err && err.name === "AbortError") return;
      if (controller !== ctl) return;
      errCodeStr = errorCode(err);
      finishWith("error");
    } finally {
      if (controller === ctl) controller = null;
    }
  }

  textarea.addEventListener("input", syncComposer);
  textarea.addEventListener("keydown", (evt) => {
    // 中文输入法选词时的 Enter 不发送。
    if (evt.key !== "Enter" || evt.shiftKey || evt.isComposing || evt.keyCode === 229) return;
    evt.preventDefault();
    if (!isBusy()) submitQuery(textarea.value);
  });

  syncToolbar();
  syncComposer();
  renderAnswer();
  renderEvidence();
  textarea.focus({ preventScroll: true });

  return {
    update(newCtx) {
      const kbChanged = newCtx.kb !== ctx.kb;
      ctx = newCtx;
      // 换库后旧回答和证据不再对应当前库，直接回到空闲态（输入框内容保留）。
      if (kbChanged) {
        resetToIdle();
        renderAnswer();
        renderEvidence();
      } else if (phase === "idle" && idleKey() !== lastIdleKey) {
        renderAnswer();
      }
      syncToolbar();
      syncComposer();
    },
    destroy() {
      stopTimers();
      if (controller) controller.abort();
    },
  };
}
