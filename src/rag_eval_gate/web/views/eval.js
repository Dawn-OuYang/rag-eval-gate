// 评测看板页：裁决首屏、双层防篡改验签台、消融对比三线表、SVG 图表与后台评测任务。
import {
  bundleUrl, cancelEvalJob, createEvalJob, errorCode, getEvalJob, listRuns, verifyRun,
} from "../api.js";
import { barChart } from "../charts.js";
import {
  badge, banner, btn, emptyState, fmtDate, fmtFixed, fmtMs, fmtTime, h, isNum, mount, openModal, pager, skeleton,
} from "../dom.js";
import { GATES, M, STRATEGIES, errText, strategyShort } from "../messages.js";

// 与 policies/default.yaml 的 absolute 段逐项一致：recall_at_5_min / mrr_at_5_min / refusal_accuracy_min。
const POLICY = { recall_at_5: 0.75, mrr_at_5: 0.60, refusal_accuracy: 0.80 };
const HIST_LIMIT = 15;
const STRAT_ORDER = new Map(STRATEGIES.map((s, idx) => [s.id, idx]));

function belowPolicy(metrics, key) {
  const v = metrics && metrics[key];
  return isNum(v) && v < POLICY[key];
}

function sortStrategies(runs) {
  return [...(runs || [])].sort((a, b) => {
    const ia = STRAT_ORDER.has(a.strategy) ? STRAT_ORDER.get(a.strategy) : 99;
    const ib = STRAT_ORDER.has(b.strategy) ? STRAT_ORDER.get(b.strategy) : 99;
    return ia - ib;
  });
}

function metricCell(metrics, key, checkPolicy = true) {
  const v = metrics && metrics[key];
  const fail = checkPolicy && key in POLICY && belowPolicy(metrics, key);
  return h("td", {
    class: "num" + (fail ? " is-fail" : ""),
    title: fail ? M.eval.belowThreshold(POLICY[key].toFixed(2)) : undefined,
  }, fail ? "✕ " : null, fmtFixed(v, 4));
}

function gateBadge(dec) {
  const g = GATES[dec] || { label: dec || M.common.dash, tone: "muted" };
  return badge(g.tone, g.label);
}

function stampText(dec) {
  if (dec === "PASS") return M.eval.stampPass;
  if (dec === "HOLD") return M.eval.stampHold;
  return M.eval.stampReject;
}

function stampTone(dec) {
  if (dec === "PASS") return "tone-ok";
  if (dec === "HOLD") return "tone-warn";
  return "tone-error";
}

// 双层核验展示：可同时用于看板右侧验签台与运行详情页。
function renderAuditLayers(res) {
  if (!res) {
    return h("div", { class: "audit-layers" },
      h("div", { class: "audit-layer" },
        h("div", { class: "audit-layer-head" },
          h("span", { class: "audit-layer-title" }, M.eval.layer1Title),
          h("span", { class: "audit-layer-status is-muted" }, M.eval.layer1Idle)),
        h("div", { class: "audit-files" },
          M.eval.auditBundleFiles.map((name) => h("span", { class: "audit-file-pill" }, name)))),
      h("div", { class: "audit-layer" },
        h("div", { class: "audit-layer-head" },
          h("span", { class: "audit-layer-title" }, M.eval.layer2Title),
          h("span", { class: "audit-layer-status is-muted" }, M.eval.layer2Idle)),
        h("div", { class: "audit-layer-detail" }, M.eval.auditIdleHint)));
  }

  const findings = Array.isArray(res.findings) ? res.findings : [];
  const fileFindings = findings.filter((f) => f.status !== "RECOMPUTE_MISMATCH");
  const recomputeFindings = findings.filter((f) => f.status === "RECOMPUTE_MISMATCH");
  const l1Pass = res.exit_code !== 30;
  const l2Pass = res.exit_code === 0;
  const l2Skip = res.exit_code === 30;

  const l1Detail = fileFindings.length
    ? h("div", { class: "audit-files" }, fileFindings.map((f) => {
      const ok = f.status === "OK";
      const label = ok ? `${f.name} · ${f.detail || "OK"}` : `${f.name} · ${f.status}`;
      return h("span", {
        class: "audit-file-pill " + (ok ? "is-ok" : "is-fail"),
        title: f.detail || f.status,
      }, label);
    }))
    : h("div", { class: "audit-layer-detail" }, M.eval.verifyPass);

  const l2Text = l2Pass
    ? M.eval.verifyPass
    : l2Skip
      ? M.eval.layer2Skip
      : recomputeFindings.map((f) => `${f.name}: ${f.detail}`).join("；") || M.eval.verifyRecompute;

  return h("div", { class: "audit-layers" },
    h("div", { class: "audit-layer " + (l1Pass ? "is-pass" : "is-fail") },
      h("div", { class: "audit-layer-head" },
        h("span", { class: "audit-layer-title" }, M.eval.layer1Title),
        h("span", { class: "audit-layer-status " + (l1Pass ? "is-ok" : "is-fail") },
          l1Pass ? M.eval.layerPass : M.eval.layerFail30)),
      l1Detail),
    h("div", { class: "audit-layer " + (l2Pass ? "is-pass" : l2Skip ? "" : "is-fail") },
      h("div", { class: "audit-layer-head" },
        h("span", { class: "audit-layer-title" }, M.eval.layer2Title),
        h("span", { class: "audit-layer-status " + (l2Pass ? "is-ok" : l2Skip ? "is-muted" : "is-fail") },
          l2Pass ? M.eval.layer2Ok : l2Skip ? M.eval.layer2Skip : M.eval.layerFail31)),
      h("div", { class: "audit-layer-detail" }, l2Text)));
}

function verifyBanner(res, prefix) {
  const wrap = (text) => (prefix ? M.eval.verifyFor(prefix, text) : text);
  if (res.loading) return banner("info", wrap(M.eval.verifying));
  if (res.error) return banner("error", wrap(errText(res.error)));
  const tone = res.exit_code === 0 ? "ok" : "error";
  const summary = res.exit_code === 0
    ? M.eval.verifyPass
    : res.exit_code === 30
      ? M.eval.verifyTamper((res.findings || []).filter((f) => f.status !== "OK").map((f) => f.name).join("、") || M.eval.verifyTamperFallback)
      : M.eval.verifyRecompute;
  return h("div", { class: "stack-xs" },
    banner(tone, wrap(summary)),
    renderAuditLayers(res));
}

export { POLICY, verifyBanner };

export function renderView(root, initialCtx) {
  let ctx = initialCtx;
  let data = null;
  let selectedGroup = null;
  let activeCat = "all";
  let activeAuditRunId = null;
  let activeJobId = null;
  let jobState = ctx.status && ctx.status.eval_job;
  let jobBannerMsg = null;
  let jobPollTimer = null;
  let destroyed = false;
  const verifyState = {};
  let histOffset = 0;
  let loadError = null;
  let lastGate = null;

  const topBanner = banner("info", M.eval.benchFixedBanner);
  const jobArea = h("div", { class: "stack-sm" });
  const boardArea = h("div", { class: "stack" });

  // 运行评测弹窗（默认 bm25：几秒出结论，适合现场演示）
  let chosenStrat = "bm25";
  const rerankHint = banner("warn", M.eval.jobRerankWarn);
  rerankHint.hidden = true;
  const radioList = h("div", { class: "radio-list" },
    STRATEGIES.map((st) => {
      const inp = h("input", {
        type: "radio", name: "eval-strat", value: st.id, checked: st.id === chosenStrat,
        onchange: () => { chosenStrat = st.id; rerankHint.hidden = chosenStrat !== "hybrid_rerank"; },
      });
      return h("label", { class: "radio-row" }, inp, h("span", {}, st.label));
    }));
  const jobCancelDlg = btn(M.common.cancel, () => jobDialog.close("cancel"));
  const jobConfirmDlg = btn(M.eval.jobStart, () => jobDialog.close("start"), { kind: "btn-primary" });
  const jobDialog = h("dialog", { class: "modal", "aria-labelledby": "job-dlg-title" },
    h("h2", { id: "job-dlg-title" }, M.eval.jobTitle),
    h("p", { class: "muted m-0" }, M.eval.jobStrategyLabel),
    radioList,
    rerankHint,
    h("div", { class: "modal-actions" }, jobCancelDlg, jobConfirmDlg));

  mount(root, h("div", { class: "stack" }, topBanner, jobArea, boardArea, jobDialog));

  function benchReady() {
    const b = ctx.status && ctx.status.kbs && ctx.status.kbs.benchmark;
    return Boolean(b && (b.index_state === "ready" || b.index_state === "stale"));
  }

  function isJobBusy() {
    return Boolean(jobState && (jobState.state === "running" || jobState.state === "cancelling"));
  }

  function renderJobArea() {
    const nodes = [];
    if (jobBannerMsg) nodes.push(banner(jobBannerMsg.tone, jobBannerMsg.text));
    if (isJobBusy()) {
      const total = jobState.total || 200;
      const done = jobState.done || 0;
      const cancelling = jobState.state === "cancelling";
      const msg = cancelling ? M.eval.jobCancelling : M.eval.jobRunning(jobState.strategy, done, total);
      nodes.push(h("div", { class: "job-card" + (cancelling ? " is-cancelling" : "") },
        h("div", { class: "spread" },
          h("span", { class: "fw-6", role: "status" }, msg),
          cancelling ? null : btn(M.eval.jobCancelBtn, cancelActiveJob, { kind: "btn-danger btn-sm" })),
        h("progress", { class: "job-progress", max: total, value: done, "aria-label": M.eval.jobProgressLabel })));
    }
    mount(jobArea, nodes);
  }

  async function cancelActiveJob() {
    if (!jobState) return;
    try {
      jobState = await cancelEvalJob(jobState.job_id);
      renderJobArea();
    } catch (err) {
      ctx.showToast(errText(errorCode(err)));
    }
  }

  async function finishJob(j) {
    activeJobId = null;
    if (j.state === "cancelled") {
      jobBannerMsg = { tone: "muted", text: M.eval.jobCancelledBanner };
    } else if (j.state === "succeeded") {
      const dec = (GATES[j.decision] && GATES[j.decision].label) || j.decision;
      jobBannerMsg = { tone: "ok", text: M.eval.jobSucceededBanner(strategyShort(j.strategy), dec) };
      await loadRuns(j.run_id);
    } else if (j.state === "failed") {
      jobBannerMsg = { tone: "error", text: errText(j.error_code || "eval_failed") };
    }
    renderJobArea();
    renderBoard();
    await ctx.refreshStatus();
  }

  function startJobPoll(jobId) {
    activeJobId = jobId;
    clearTimeout(jobPollTimer);
    const step = async () => {
      if (destroyed || activeJobId !== jobId) return;
      let j;
      try {
        j = await getEvalJob(jobId);
      } catch (err) {
        if (errorCode(err) === "job_missing") { activeJobId = null; return; }
        jobPollTimer = setTimeout(step, 2000);
        return;
      }
      if (destroyed) return;
      jobState = j;
      renderJobArea();
      if (j.state === "running" || j.state === "cancelling") {
        jobPollTimer = setTimeout(step, 900);
        return;
      }
      await finishJob(j);
    };
    step();
  }

  function openRunModal(opener) {
    chosenStrat = "bm25";
    rerankHint.hidden = true;
    jobDialog.querySelectorAll('input[name="eval-strat"]').forEach((r) => { r.checked = r.value === "bm25"; });
    jobDialog.returnValue = "cancel";
    openModal(jobDialog, {
      focus: jobCancelDlg,
      returnTo: opener,
      async onClose(val) {
        if (val !== "start") return;
        jobBannerMsg = null;
        try {
          const job = await createEvalJob({ strategy: chosenStrat, top_k: 5 });
          jobState = job;
          renderJobArea();
          renderBoard();
          startJobPoll(job.job_id);
          await ctx.refreshStatus();
        } catch (err) {
          ctx.showToast(errText(errorCode(err)));
        }
      },
    });
  }

  async function runVerify(runId) {
    activeAuditRunId = runId;
    verifyState[runId] = { loading: true };
    renderBoard();
    try {
      verifyState[runId] = await verifyRun(runId);
    } catch (err) {
      verifyState[runId] = { error: errorCode(err) };
    }
    renderBoard();
  }

  function viewMetrics(run) {
    const m = run && run.metrics;
    if (!m) return null;
    if (activeCat === "all") return m;
    const sub = m.by_category && m.by_category[activeCat];
    if (!sub) return null;
    if (activeCat === "refusal") {
      return {
        recall_at_5: null,
        mrr_at_5: null,
        refusal_accuracy: sub.refusal_accuracy,
        false_refusal_rate: null,
      };
    }
    return {
      recall_at_5: sub.recall_at_5,
      mrr_at_5: sub.mrr_at_5,
      refusal_accuracy: sub.refusal_accuracy,
      false_refusal_rate: null,
    };
  }

  function renderVerdictHero(sortedRuns, grpObj) {
    if (!sortedRuns.length) return null;
    const passRuns = sortedRuns.filter((r) => r.decision === "PASS");
    const leadRun = passRuns[0]
      || sortedRuns.find((r) => r.strategy === "hybrid_rerank")
      || sortedRuns[0];
    const hybridRun = sortedRuns.find((r) => r.strategy === "hybrid");
    const lm = leadRun.metrics || {};
    const hm = hybridRun && hybridRun.run_id !== leadRun.run_id ? hybridRun.metrics : null;

    const dec = leadRun.decision || "REJECT";
    const isPass = dec === "PASS";
    const isHold = !isPass && sortedRuns.some((r) => r.decision === "HOLD") && dec === "HOLD";
    const headline = isPass
      ? M.eval.verdictTitlePass(strategyShort(leadRun.strategy))
      : isHold
        ? M.eval.verdictTitleHold
        : M.eval.verdictTitleReject(passRuns.length, sortedRuns.length);

    const ppDelta = (key) => {
      if (!hm || !isNum(lm[key]) || !isNum(hm[key])) return null;
      const d = (lm[key] - hm[key]) * 100;
      return `${d >= 0 ? "+" : ""}${d.toFixed(2)} pp`;
    };
    const recDelta = ppDelta("recall_at_5");
    const mrrDelta = ppDelta("mrr_at_5");
    const leadText = isPass
      ? M.eval.verdictLeadPass(leadRun.strategy, lm.n_total || 200, recDelta)
      : M.eval.verdictLeadFail(leadRun.strategy, lm.n_total || 200);

    const kpiTile = (label, valText, subText, toneCls, valFail) => h("div", { class: "verdict-kpi" },
      h("div", { class: "verdict-kpi-label" }, label),
      h("div", { class: "verdict-kpi-val" + (valFail ? " is-fail" : "") }, valText),
      h("div", { class: "verdict-kpi-sub" + (toneCls ? " " + toneCls : "") }, subText));

    const falseRefPct = isNum(lm.false_refusal_rate)
      ? `误拒 ${(lm.false_refusal_rate * 100).toFixed(2)}%`
      : M.common.dash;

    const verdictCard = h("div", { class: "verdict-card" },
      h("div", {},
        h("div", { class: "verdict-head" },
          h("div", { class: "verdict-head-main" },
            h("div", { class: "eyebrow" }, M.eval.verdictEyebrow(
              grpObj ? grpObj.group_key : M.common.dash,
              String(leadRun.index_sha256 || "").slice(0, 8) || "—",
              leadRun.top_k || 5,
              lm.n_total)),
            h("h2", { class: "verdict-title" }, headline)),
          h("div", { class: "gate-stamp " + stampTone(dec) }, stampText(dec))),
        h("p", { class: "verdict-lead" }, leadText)),
      h("div", { class: "verdict-kpis" },
        kpiTile(
          `Recall@5 · ≥ ${POLICY.recall_at_5.toFixed(2)}`,
          fmtFixed(lm.recall_at_5, 4),
          recDelta ? `${recDelta} vs hybrid` : `${passRuns.length}/${sortedRuns.length} 策略达标`,
          belowPolicy(lm, "recall_at_5") ? "is-fail" : "is-ok",
          belowPolicy(lm, "recall_at_5"),
        ),
        kpiTile(
          `MRR@5 · ≥ ${POLICY.mrr_at_5.toFixed(2)}`,
          fmtFixed(lm.mrr_at_5, 4),
          mrrDelta ? `${mrrDelta} vs hybrid` : leadRun.strategy,
          belowPolicy(lm, "mrr_at_5") ? "is-fail" : "is-ok",
          belowPolicy(lm, "mrr_at_5"),
        ),
        kpiTile(
          `域外拒答 · ≥ ${POLICY.refusal_accuracy.toFixed(2)}`,
          fmtFixed(lm.refusal_accuracy, 4),
          falseRefPct,
          belowPolicy(lm, "refusal_accuracy") ? "is-fail" : "is-ok",
          belowPolicy(lm, "refusal_accuracy"),
        ),
        kpiTile(
          "检索延迟 · p50 / p95",
          `${fmtMs(leadRun.p50_ms)} / ${fmtMs(leadRun.p95_ms)}`,
          `${fmtDate(leadRun.created_at)} · ${passRuns.length}/${sortedRuns.length} 达标`,
          "",
          false,
        )));

    const auditRun = sortedRuns.find((r) => r.run_id === activeAuditRunId) || leadRun;
    const vRes = verifyState[auditRun.run_id];
    const auditBody = !auditRun.bundle_available
      ? banner("warn", M.eval.auditMissing)
      : vRes && vRes.loading
        ? banner("info", M.eval.verifying)
        : vRes && vRes.error
          ? banner("error", errText(vRes.error))
          : renderAuditLayers(vRes || null);

    const auditCard = h("div", { class: "audit-card" },
      h("div", { class: "audit-top" },
        h("div", {},
          h("div", { class: "eyebrow" }, M.eval.auditEyebrow),
          h("div", { class: "audit-title mono" }, M.eval.auditBundleTitle(auditRun.run_id))),
        h("div", { class: "row-gap gap-4" },
          btn(M.eval.verifyBtn, () => runVerify(auditRun.run_id), {
            kind: "btn-primary btn-sm",
            title: M.eval.verifyTitle,
            disabled: !auditRun.bundle_available,
            busy: Boolean(vRes && vRes.loading),
          }),
          auditRun.bundle_available
            ? h("a", { class: "btn btn-sm", href: bundleUrl(auditRun.run_id), download: "" }, M.eval.bundleBtn)
            : null)),
      sortedRuns.length > 1
        ? h("div", { class: "audit-tabs" }, sortedRuns.map((r) => h("button", {
          type: "button",
          class: "tab-chip" + (r.run_id === auditRun.run_id ? " is-active" : ""),
          onclick: () => { activeAuditRunId = r.run_id; renderBoard(); },
        }, r.strategy)))
        : null,
      auditBody);

    return h("section", { class: "verdict-hero" }, verdictCard, auditCard);
  }

  function renderCharts(runs) {
    if (!runs.length) return null;
    const isAll = activeCat === "all";
    const rows = (key, withFail) => runs.map((r) => {
      const m = viewMetrics(r);
      return {
        label: r.strategy,
        value: m ? m[key] : null,
        fail: withFail ? belowPolicy(m, key) : false,
        pass: isAll && r.decision === "PASS" && !(withFail && belowPolicy(m, key)),
      };
    });
    const latRows = (key) => runs.map((r) => ({ label: r.strategy, value: r[key], pass: r.decision === "PASS" }));
    const fixed4 = (v) => v.toFixed(4);
    const policyChart = (key, title, showTh) => barChart({
      title, max: 1,
      threshold: showTh ? POLICY[key] : undefined,
      thresholdLabel: showTh ? M.eval.thresholdLabel(POLICY[key].toFixed(2)) : undefined,
      rows: rows(key, isAll), format: fixed4,
    });
    const frValues = runs.map((r) => r.metrics && r.metrics.false_refusal_rate).filter(isNum);
    const frMax = Math.max(0.1, Math.ceil(Math.max(0, ...frValues) * 10) / 10);
    const latMax = Math.max(10000, ...runs.flatMap((r) => [r.p50_ms, r.p95_ms]).filter(isNum));
    if (activeCat === "refusal") {
      return h("div", { class: "charts-grid" },
        policyChart("refusal_accuracy", M.eval.chartRefAcc, true),
        barChart({ title: M.eval.chartP50, log: true, max: latMax, rows: latRows("p50_ms"), format: fmtMs }),
        barChart({ title: M.eval.chartP95, log: true, max: latMax, rows: latRows("p95_ms"), format: fmtMs }));
    }
    return h("div", { class: "charts-grid" },
      policyChart("recall_at_5", M.eval.chartRecall, true),
      policyChart("mrr_at_5", M.eval.chartMrr, true),
      policyChart("refusal_accuracy", M.eval.chartRefAcc, isAll),
      isAll ? barChart({ title: M.eval.chartFalseRef, max: frMax, rows: rows("false_refusal_rate", false), format: fixed4 }) : null,
      barChart({ title: M.eval.chartP50, log: true, max: latMax, rows: latRows("p50_ms"), format: fmtMs }),
      barChart({ title: M.eval.chartP95, log: true, max: latMax, rows: latRows("p95_ms"), format: fmtMs }));
  }

  function runButton() {
    const busy = isJobBusy();
    const ready = benchReady();
    const reason = busy ? M.eval.runDisabledBusy : !ready ? M.eval.runDisabledIndex : null;
    return h("div", { class: "row-gap" },
      reason ? h("span", { class: "muted txt-md" }, reason) : null,
      btn(M.eval.runEvalBtn, (e) => openRunModal(e.currentTarget), { kind: "btn-primary", disabled: Boolean(reason) }));
  }

  function renderCompare(cmpRuns) {
    const isAll = activeCat === "all";
    const cmpRows = cmpRuns.map((r) => {
      const m = viewMetrics(r);
      return h("tr", { class: r.decision === "PASS" ? "is-winner" : null },
        h("td", {}, h("div", { class: "cell-strategy" },
          h("span", { class: "fw-6" }, strategyShort(r.strategy)),
          h("span", { class: "mono muted txt-xs" }, r.strategy))),
        h("td", {}, gateBadge(r.decision)),
        metricCell(m, "recall_at_5", isAll),
        metricCell(m, "mrr_at_5", isAll),
        metricCell(m, "refusal_accuracy", isAll),
        metricCell(m, "false_refusal_rate", false),
        h("td", { class: "num" }, fmtMs(r.p50_ms)),
        h("td", { class: "num" }, fmtMs(r.p95_ms)),
        h("td", {}, h("div", { class: "row-gap nowrap" },
          btn(M.eval.inspectBtn, () => ctx.navigate(`#/eval/${encodeURIComponent(r.run_id)}`), { kind: "btn-sm" }),
          btn(M.eval.verifyBtn, () => runVerify(r.run_id), {
            kind: "btn-sm", title: M.eval.verifyTitle, disabled: !r.bundle_available,
            busy: Boolean(verifyState[r.run_id] && verifyState[r.run_id].loading),
          }),
          r.bundle_available
            ? h("a", { class: "btn btn-sm", href: bundleUrl(r.run_id), download: "" }, M.eval.bundleBtn)
            : null)));
    });
    return h("div", { class: "table-wrap" }, h("table", {},
      h("thead", {}, h("tr", {},
        h("th", {}, M.eval.colStrategy), h("th", {}, M.eval.colGate),
        h("th", { class: "num" }, M.eval.colRecall), h("th", { class: "num" }, M.eval.colMrr),
        h("th", { class: "num" }, M.eval.colRefAcc), h("th", { class: "num" }, M.eval.colFalseRef),
        h("th", { class: "num" }, M.eval.colP50), h("th", { class: "num" }, M.eval.colP95),
        h("th", {}, M.eval.colActions))),
      h("tbody", {}, cmpRows)));
  }

  function renderCategoryBar(cmpRuns) {
    const sample = cmpRuns.find((r) => r.metrics && r.metrics.by_category);
    if (!sample) return null;
    const byCat = sample.metrics.by_category;
    const totalN = sample.metrics.n_total;
    const btns = M.eval.categories
      .filter((c) => c.id === "all" || Boolean(byCat[c.id]))
      .map((c) => {
        const count = c.id === "all" ? totalN : (byCat[c.id] && byCat[c.id].n);
        return h("button", {
          type: "button",
          class: "tab-chip" + (activeCat === c.id ? " is-active" : ""),
          onclick: () => { activeCat = c.id; renderBoard(); },
        }, count ? `${c.label} ${count}` : c.label);
      });
    return h("div", { class: "cat-tabs" }, btns);
  }

  function renderHistory() {
    const histRows = data.items.slice(histOffset, histOffset + HIST_LIMIT).map((r) => h("tr", {},
      h("td", {}, h("button", {
        type: "button", class: "link-btn mono",
        onclick: () => ctx.navigate(`#/eval/${encodeURIComponent(r.run_id)}`),
      }, r.run_id)),
      h("td", { class: "mono" }, r.strategy),
      h("td", {}, gateBadge(r.decision)),
      metricCell(r.metrics, "recall_at_5"),
      metricCell(r.metrics, "refusal_accuracy"),
      h("td", { class: "mono muted txt-sm" }, r.group_key),
      h("td", { class: "mono muted txt-sm nowrap" }, fmtTime(r.created_at))));
    return h("section", { class: "card stack-sm" },
      h("div", { class: "stack-xs" },
        h("div", { class: "eyebrow" }, M.eval.histEyebrow),
        h("h2", { class: "section-title" }, M.eval.historyTitle)),
      h("div", { class: "table-wrap" }, h("table", {},
        h("thead", {}, h("tr", {},
          h("th", {}, M.eval.colRunId), h("th", {}, M.eval.colStrategy), h("th", {}, M.eval.colGate),
          h("th", { class: "num" }, M.eval.colRecall), h("th", { class: "num" }, M.eval.colRefAcc),
          h("th", {}, M.eval.colGroup), h("th", {}, M.eval.colTime))),
        h("tbody", {}, histRows))),
      pager({
        offset: histOffset, limit: HIST_LIMIT, total: data.items.length, unit: M.common.runsUnit,
        onChange: (nextOff) => { histOffset = nextOff; renderBoard(); },
      }));
  }

  function renderBoard() {
    lastGate = `${isJobBusy()}|${benchReady()}`;
    if (loadError) {
      mount(boardArea, banner("error", errText(loadError), btn(M.common.retry, () => loadRuns(), { kind: "btn-sm" })));
      return;
    }
    if (!data) { mount(boardArea, h("div", { class: "card" }, skeleton(6))); return; }
    if (!data.items.length) {
      mount(boardArea, h("div", { class: "card" },
        emptyState([M.eval.emptyRuns, " ", h("code", { class: "code-inline" }, M.eval.emptyRunsCli)], runButton())));
      return;
    }

    const groups = data.groups || [];
    const curKey = selectedGroup || data.default_group_key;
    const grpObj = groups.find((g) => g.group_key === curKey) || groups[0];
    const grpIds = new Set(grpObj ? grpObj.run_ids : []);
    const cmpRuns = sortStrategies(data.items.filter((r) => grpIds.has(r.run_id)));

    const groupSel = h("select", {
      id: "eval-group",
      onchange: (e) => { selectedGroup = e.target.value; activeCat = "all"; activeAuditRunId = null; renderBoard(); },
    }, groups.map((g) => h("option", { value: g.group_key },
      M.eval.groupOption(g, g.group_key === data.default_group_key, fmtDate(g.latest_created_at)))));
    if (grpObj) groupSel.value = grpObj.group_key;

    const sampleCat = activeCat !== "all" && cmpRuns[0] && cmpRuns[0].metrics && cmpRuns[0].metrics.by_category
      ? cmpRuns[0].metrics.by_category[activeCat]
      : null;
    const catMeta = M.eval.categories.find((c) => c.id === activeCat);
    const matrixNote = sampleCat && catMeta
      ? M.eval.catSubNote(catMeta.label, sampleCat.n)
      : M.eval.policyNote(POLICY);

    mount(boardArea,
      h("div", { class: "card toolbar-card" },
        h("label", { class: "row-gap", for: "eval-group" }, h("span", { class: "fw-7" }, M.eval.groupLabel), groupSel),
        runButton()),
      grpObj && grpObj.group_key.startsWith("solo-") ? banner("muted", M.eval.soloNotice) : null,
      renderVerdictHero(cmpRuns, grpObj),
      h("section", { class: "stack-sm" },
        h("div", { class: "spread" },
          h("div", { class: "stack-xs" },
            h("div", { class: "eyebrow" }, M.eval.cmpEyebrow),
            h("h2", { class: "section-title" }, M.eval.cmpTitle)),
          renderCategoryBar(cmpRuns)),
        h("span", { class: "muted txt-sm" }, matrixNote),
        renderCompare(cmpRuns)),
      renderCharts(cmpRuns),
      renderHistory());
  }

  async function loadRuns(focusRunId) {
    loadError = null;
    try {
      data = await listRuns(200, 0);
      if (focusRunId) {
        const hit = data.items.find((r) => r.run_id === focusRunId);
        if (hit) { selectedGroup = hit.group_key; activeCat = "all"; activeAuditRunId = focusRunId; }
      }
    } catch (err) {
      loadError = errorCode(err);
    }
    if (!destroyed) renderBoard();
  }

  renderJobArea();
  renderBoard();
  if (isJobBusy() && jobState.job_id) startJobPoll(jobState.job_id);
  loadRuns();

  return {
    update(newCtx) {
      ctx = newCtx;
      const incoming = ctx.status && ctx.status.eval_job;
      if (incoming && (!jobState || incoming.job_id !== jobState.job_id || incoming.state !== jobState.state)) {
        jobState = incoming;
        renderJobArea();
        if (isJobBusy() && activeJobId !== incoming.job_id) startJobPoll(incoming.job_id);
      }
      if (`${isJobBusy()}|${benchReady()}` !== lastGate) renderBoard();
    },
    destroy() {
      destroyed = true;
      clearTimeout(jobPollTimer);
    },
  };
}
