// 评测运行详情、错题筛选列表与单题四档 top_k=20 重放定位页。
import {
  bundleUrl, errorCode, getRun, getRunItem, listRunItems, replayRunItem, runReport, verifyRun,
} from "../api.js";
import {
  badge, banner, btn, emptyState, fmtFixed, fmtInt, fmtMs, fmtTime, h, isNum, mount, pager, skeleton, spinner,
} from "../dom.js";
import { CHECK_STATUS, FAILURES, GATES, M, STRATEGIES, VERDICTS, errText, strategyShort } from "../messages.js";
import { POLICY, verifyBanner } from "./eval.js";

const ITEMS_LIMIT = 50;

export function renderView(root, ctx) {
  const { runId, qid } = ctx.route.params;
  if (qid) return renderItemDetail(root, ctx, runId, qid);
  return renderRunOverview(root, ctx, runId);
}

function alignmentBanners(align) {
  if (!align) return null;
  const nodes = [];
  if (align.dataset !== "ok") nodes.push(banner("warn", M.eval.alignDatasetMismatch));
  if (align.index === "changed") nodes.push(banner("warn", M.eval.alignIndexChanged));
  return nodes;
}

function failureBadge(ft, useFull = false) {
  const f = FAILURES[ft] || { short: ft, full: ft, tone: "muted" };
  return badge(f.tone, useFull ? f.full : f.short, { title: f.full });
}

function gateBadge(dec) {
  const g = GATES[dec] || { label: dec || M.common.dash, tone: "muted" };
  return badge(g.tone, g.label);
}

function metricTiles(metrics) {
  if (!metrics) return null;
  const tiles = [
    ["recall_at_5", M.eval.colRecall],
    ["mrr_at_5", M.eval.colMrr],
    ["refusal_accuracy", M.eval.colRefAcc],
    ["false_refusal_rate", M.eval.colFalseRef],
  ].map(([key, label]) => {
    const v = metrics[key];
    const th = POLICY[key];
    const fail = isNum(th) && isNum(v) && v < th;
    return h("div", { class: "metric-tile" + (fail ? " is-fail" : "") },
      h("div", { class: "metric-label" }, label),
      h("div", { class: "metric-value" }, fmtFixed(v, 4), fail ? " ✕" : null),
      h("div", { class: "metric-note" }, isNum(th) ? M.eval.thresholdLabel(`≥ ${th.toFixed(2)}`) : M.eval.noThreshold));
  });
  return h("div", { class: "metric-grid" }, tiles);
}

function renderRunOverview(root, ctx, runId) {
  let runRec = null;
  let rep = null;
  let repMissing = false;
  let repErr = null;
  let verifyRes = null;
  let itemsData = null;
  let itemsLoading = false;
  let itemsErr = null;
  let failureFilter = "";
  let onlyFailed = true;
  let offset = 0;

  const topBar = h("div", { class: "spread" },
    btn("← " + M.eval.backToBoard, () => ctx.navigate("#/eval")),
    h("span", { class: "mono muted txt-sm" }, runId));
  const reportArea = h("section", { class: "card stack-sm" });
  const diagArea = h("section", { class: "card stack-sm" });

  mount(root, h("div", { class: "stack" },
    banner("info", M.eval.benchFixedBanner), topBar, reportArea, diagArea));

  async function doVerify() {
    verifyRes = { loading: true };
    renderReport();
    try {
      verifyRes = await verifyRun(runId);
    } catch (err) {
      verifyRes = { error: errorCode(err) };
    }
    renderReport();
  }

  function reportTables() {
    const reasons = rep.reasons || [];
    const checks = rep.checks || [];
    const reasonTable = reasons.length ? h("div", { class: "stack-xs" },
      h("h3", { class: "sub-title" }, M.eval.reasonsTitle),
      h("div", { class: "table-wrap" }, h("table", {},
        h("thead", {}, h("tr", {},
          h("th", {}, M.eval.colMetric), h("th", { class: "num" }, M.eval.colActual),
          h("th", { class: "num" }, M.eval.colLimit), h("th", {}, M.eval.colReason))),
        h("tbody", {}, reasons.map((r) => h("tr", {},
          h("td", { class: "mono" }, r.metric || r.code),
          h("td", { class: "num is-fail" }, String(r.actual)),
          h("td", { class: "num" }, String(r.threshold)),
          h("td", {}, r.message))))))) : null;
    const checkTable = checks.length ? h("div", { class: "stack-xs" },
      h("h3", { class: "sub-title" }, M.eval.checksTitle),
      h("div", { class: "table-wrap" }, h("table", {},
        h("thead", {}, h("tr", {}, h("th", {}, M.eval.colCheck), h("th", {}, M.eval.colResult))),
        h("tbody", {}, checks.map((c) => {
          const st = CHECK_STATUS[c.status] || { label: c.status, tone: "muted" };
          return h("tr", {}, h("td", { class: "mono" }, c.name), h("td", {}, badge(st.tone, st.label)));
        }))))) : null;
    return [reasonTable, checkTable];
  }

  function renderReport() {
    if (!runRec) { mount(reportArea, skeleton(4)); return; }
    const head = h("div", { class: "spread" },
      h("div", { class: "stack-xs" },
        h("div", { class: "eyebrow" }, M.eval.diagEyebrow),
        h("div", { class: "row-gap" }, h("h2", { class: "section-title" }, M.eval.reportTitle), gateBadge(runRec.decision)),
        h("span", { class: "muted txt-md" }, M.eval.runMeta(strategyShort(runRec.strategy), fmtTime(runRec.created_at)))),
      h("div", { class: "row-gap" },
        btn(M.eval.verifyBtn, doVerify, {
          kind: "btn-sm", title: M.eval.verifyTitle, disabled: repMissing, busy: Boolean(verifyRes && verifyRes.loading),
        }),
        !repMissing ? h("a", { class: "btn btn-sm", href: bundleUrl(runId), download: "" }, M.eval.bundleBtn) : null));
    const verBlock = verifyRes ? verifyBanner(verifyRes) : null;

    if (repMissing || repErr) {
      mount(reportArea, head, verBlock, metricTiles(runRec.metrics),
        repMissing ? banner("warn", M.eval.bundleMissing) : banner("error", errText(repErr)));
      return;
    }
    mount(reportArea, head, verBlock, metricTiles(runRec.metrics), reportTables(),
      h("div", { class: "mono muted txt-sm" }, M.eval.perfLine(fmtMs(rep.p50_ms), fmtMs(rep.p95_ms),
        fmtInt(rep.index_manifest && rep.index_manifest.chunk_count))));
  }

  function itemsTable() {
    const rows = (itemsData.items || []).map((it) => h("tr", {},
      h("td", {}, h("button", {
        type: "button", class: "link-btn mono",
        onclick: () => ctx.navigate(`#/eval/${encodeURIComponent(runId)}/${encodeURIComponent(it.qid)}`),
      }, it.qid)),
      h("td", {}, it.category),
      h("td", {}, h("div", { class: "row-gap gap-4" },
        (it.failure_types || []).length ? it.failure_types.map((f) => failureBadge(f, false)) : failureBadge("ok"))),
      h("td", { class: "num" }, it.first_hit_rank === null || it.first_hit_rank === undefined ? M.common.dash : String(it.first_hit_rank)),
      h("td", { class: "num" }, fmtFixed(it.refusal_signal, 4)),
      h("td", { class: "cell-clip", title: it.question || undefined }, it.question || M.common.dash)));
    if (!rows.length) {
      return emptyState(onlyFailed && !failureFilter ? M.eval.noFailedItems : M.eval.noMatchedItems);
    }
    return h("div", { class: "table-wrap" + (itemsLoading ? " is-loading" : "") }, h("table", {},
      h("thead", {}, h("tr", {},
        h("th", {}, M.eval.colQid), h("th", {}, M.eval.colCategory), h("th", {}, M.eval.colFailure),
        h("th", { class: "num" }, M.eval.colFirstHit), h("th", { class: "num" }, M.eval.colSignal),
        h("th", {}, M.eval.colQuestion))),
      h("tbody", {}, rows)));
  }

  function renderItems() {
    if (itemsErr && !itemsData) {
      mount(diagArea, h("h2", { class: "section-title" }, M.eval.diagSectionTitle),
        banner("error", errText(itemsErr), btn(M.common.retry, loadItems, { kind: "btn-sm" })));
      return;
    }
    if (!itemsData) { mount(diagArea, skeleton(5)); return; }
    const counts = itemsData.counts || {};
    const typeSelect = h("select", {
      "aria-label": M.eval.filterType,
      disabled: itemsLoading,
      onchange: (e) => { failureFilter = e.target.value; offset = 0; loadItems(); },
    }, h("option", { value: "" }, M.eval.allTypes),
    Object.entries(FAILURES).filter(([k]) => k !== "ok").map(([k, v]) =>
      h("option", { value: k }, M.eval.typeOption(v.short, counts[k] || 0))));
    typeSelect.value = failureFilter;

    const onlyChk = h("input", {
      type: "checkbox", checked: onlyFailed, disabled: itemsLoading,
      onchange: (e) => { onlyFailed = e.target.checked; offset = 0; loadItems(); },
    });

    const header = h("div", { class: "spread" },
      h("h2", { class: "section-title" }, M.eval.diagSectionTitle),
      h("div", { class: "row-gap" },
        itemsLoading ? h("span", { class: "spinner", "aria-hidden": "true" }) : null,
        typeSelect,
        h("label", { class: "row-gap ptr gap-4" }, onlyChk, h("span", {}, M.eval.onlyFailed))));

    mount(diagArea, header, alignmentBanners(itemsData.alignment),
      itemsErr ? banner("error", errText(itemsErr), btn(M.common.retry, loadItems, { kind: "btn-sm" })) : null,
      itemsTable(),
      pager({
        offset, limit: ITEMS_LIMIT, total: itemsData.total, unit: M.common.itemsUnit,
        onChange: (nextOff) => { offset = nextOff; loadItems(); },
      }));
  }

  async function loadItems() {
    itemsLoading = true;
    itemsErr = null;
    renderItems();
    try {
      itemsData = await listRunItems(runId, {
        failure_type: failureFilter || null,
        only_failed: onlyFailed,
        limit: ITEMS_LIMIT,
        offset,
      });
    } catch (err) {
      itemsErr = errorCode(err);
    } finally {
      itemsLoading = false;
      renderItems();
    }
  }

  (async () => {
    renderReport();
    renderItems();
    try {
      runRec = await getRun(runId);
    } catch (err) {
      mount(reportArea, banner("error", errText(errorCode(err)),
        btn("← " + M.eval.backToBoard, () => ctx.navigate("#/eval"), { kind: "btn-sm" })));
      mount(diagArea);
      diagArea.hidden = true;
      return;
    }
    try {
      rep = await runReport(runId);
    } catch (err) {
      if (errorCode(err) === "bundle_missing") repMissing = true;
      else repErr = errorCode(err);
    }
    renderReport();
    await loadItems();
  })();

  return {};
}

function renderItemDetail(root, ctx, runId, qid) {
  let detail = null;
  let replayData = null;
  let replaying = false;
  let replayErr = null;

  const navRow = h("div", { class: "spread" },
    h("div", { class: "row-gap" },
      btn("← " + M.eval.detailBack, () => ctx.navigate(`#/eval/${encodeURIComponent(runId)}`)),
      btn(M.eval.backToBoard, () => ctx.navigate("#/eval"), { kind: "btn-ghost" })),
    h("span", { class: "mono muted txt-sm" }, `${runId} / ${qid}`));
  const detailArea = h("div", { class: "stack" });
  mount(root, h("div", { class: "stack" }, banner("info", M.eval.benchFixedBanner), navRow, detailArea));

  async function doReplay() {
    replaying = true;
    replayErr = null;
    renderDetail();
    try {
      replayData = await replayRunItem(runId, qid);
    } catch (err) {
      replayErr = errorCode(err);
    } finally {
      replaying = false;
      renderDetail();
    }
  }

  function replayRow(st) {
    const d = replayData.strategies[st.id];
    if (!d) return null;
    return h("tr", {},
      h("td", { class: "mono" }, st.id),
      h("td", {}, badge(d.refused ? "warn" : "ok", d.refused ? M.eval.refusedYes : M.eval.refusedNo)),
      h("td", { class: "num" }, `${fmtFixed(d.refusal_signal, 4)} / ${fmtFixed(d.threshold, 2)}`),
      h("td", { class: "num" }, fmtMs(d.latency_ms)),
      h("td", { class: "mono" }, (d.gold_ranks || []).map((r) => (r === null ? M.eval.rankOut : `#${r}`)).join(", ") || M.common.dash),
      h("td", { class: "mono txt-xs" },
        (d.top || []).slice(0, 3).map((t) => `[${t.rank}]${t.is_gold ? "✓" : ""} ${t.chunk_id}`).join(" | ")));
  }

  function renderReplaySection() {
    const nodes = [];
    if (replaying) nodes.push(h("div", { class: "card" }, spinner(M.eval.replaying)));
    if (replayErr) nodes.push(banner("error", errText(replayErr), btn(M.common.retry, doReplay, { kind: "btn-sm" })));
    if (!replayData) return nodes;

    nodes.push(h("section", { class: "card stack-sm" },
      h("h2", { class: "section-title" }, M.eval.replayTitle),
      replayData.index_matches_run ? null : banner("warn", M.eval.replayIndexWarn),
      (replayData.gold_verdicts || []).length
        ? h("div", { class: "row-gap" }, replayData.gold_verdicts.map((v, i) => {
          const info = VERDICTS[v] || { label: v, tone: "muted" };
          return badge(info.tone, M.eval.verdictLabel(i + 1, info.label));
        })) : null,
      h("div", { class: "table-wrap" }, h("table", {},
        h("thead", {}, h("tr", {},
          h("th", {}, M.eval.colReplayStrategy), h("th", {}, M.eval.colRefused),
          h("th", { class: "num" }, M.eval.colSigTh), h("th", { class: "num" }, M.eval.colLatency),
          h("th", {}, M.eval.colGoldRanks), h("th", {}, M.eval.colTop))),
        h("tbody", {}, STRATEGIES.map(replayRow))))));
    return nodes;
  }

  function summaryCard() {
    const aligned = !detail.alignment || detail.alignment.dataset === "ok";
    return h("section", { class: "card stack-sm" },
      h("div", { class: "eyebrow" }, M.eval.itemEyebrow),
      h("div", { class: "spread" },
        h("div", { class: "row-gap" },
          h("span", { class: "mono fw-7" }, detail.qid),
          badge("muted", detail.category),
          badge("muted", detail.answerable ? M.eval.answerable : M.eval.unanswerable),
          (detail.failure_types || []).length
            ? detail.failure_types.map((f) => failureBadge(f, true))
            : failureBadge("ok", true)),
        h("div", { class: "row-gap" },
          aligned ? null : h("span", { class: "muted txt-md" }, M.eval.replayNeedAlign),
          btn(M.eval.replayBtn, doReplay, { kind: "btn-primary btn-sm", disabled: !aligned, busy: replaying }))),
      h("p", { class: "q-title" }, detail.question || M.eval.questionUnavailable),
      h("div", { class: "mono muted txt-md" },
        M.eval.signalLine(detail.refused, fmtFixed(detail.refusal_signal, 4), fmtFixed(detail.threshold, 2))),
      detail.error ? h("pre", { class: "error-pre" }, String(detail.error)) : null);
  }

  function goldSection() {
    const cards = (detail.gold || []).map((g, idx) => h("div", { class: "chunk-box is-gold" },
      h("div", { class: "spread txt-md fw-6" },
        h("span", {}, M.eval.goldLabel(idx + 1, g.doc_title || g.doc_id)),
        h("span", { class: "mono" }, g.hit_rank ? M.eval.goldHitRank(g.hit_rank) : M.eval.goldNotHit)),
      h("p", { class: "my-4" }, g.anchor),
      h("div", { class: "mono muted txt-xs" },
        (g.located || []).length
          ? M.eval.goldLocated(g.located.map((l) => `${l.chunk_id}(#${l.ord})`).join(", "))
          : FAILURES.gold_stale.full)));
    return h("section", { class: "card stack-sm" },
      h("h2", { class: "section-title" }, M.eval.goldTitle),
      cards.length ? cards : h("p", { class: "muted m-0" }, M.eval.goldNone));
  }

  function retrievedSection() {
    const cards = (detail.retrieved || []).map((r) => {
      const isMissing = r.state === "missing";
      const isGold = (r.gold_indexes || []).length > 0;
      return h("article", { class: "chunk-box" + (isMissing ? " is-missing" : isGold ? " is-gold" : "") },
        h("div", { class: "spread txt-sm mb-4" },
          h("span", { class: "mono" }, `#${r.rank} · ${r.chunk_id}`, isGold ? h("span", { class: "gold-mark" }, M.eval.goldMark) : null),
          isMissing ? badge("error", M.eval.missingChunk)
            : h("span", { class: "muted" }, [r.doc_title, r.heading_path].filter(Boolean).join(" > "))),
        isMissing ? null : h("p", { class: "pre-text" }, r.text));
    });
    return h("section", { class: "card stack-sm" },
      h("h2", { class: "section-title" }, M.eval.retrievedTitle),
      cards.length ? cards : h("p", { class: "muted m-0" }, M.eval.retrievedNone));
  }

  function renderDetail() {
    if (!detail) { mount(detailArea, h("div", { class: "card" }, skeleton(6))); return; }
    mount(detailArea,
      alignmentBanners(detail.alignment),
      summaryCard(),
      renderReplaySection(),
      goldSection(),
      retrievedSection());
  }

  renderDetail();
  (async () => {
    try {
      detail = await getRunItem(runId, qid);
      renderDetail();
    } catch (err) {
      mount(detailArea, banner("error", errText(errorCode(err))));
    }
  })();

  return {};
}
