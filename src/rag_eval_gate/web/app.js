// 控制台入口：Hash 路由、顶栏三件套同步、/api/v1/status 智能轮询。
import { getStatus, rebuildIndex, errorCode } from "./api.js";
import { banner, fmtInt, h, mount, spinner } from "./dom.js";
import { M, errText } from "./messages.js";

const KB_KEY = "rag_console_kb";
const POLL_FAST = 2000;
const POLL_SLOW = 15000;

const state = {
  kb: localStorage.getItem(KB_KEY) === "playground" ? "playground" : "benchmark",
  status: null,
  route: { name: "ask", params: {}, kbLocked: false },
  viewCleanup: null,
  pollTimer: null,
  toastTimer: null,
  rebuilding: false,
};

const el = {};

function captureElements() {
  for (const id of [
    "skip-link", "brand-sub", "tabs", "nav-ask", "nav-docs", "nav-eval",
    "kb-switch", "kb-benchmark", "kb-playground", "index-badge",
    "mode-badge", "mode-pop", "conn-banner", "main", "toast",
  ]) {
    el[id] = document.getElementById(id);
  }
}

export function showToast(text) {
  el.toast.textContent = text;
  el.toast.hidden = false;
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => { el.toast.hidden = true; }, 3200);
}

const KNOWN_PATHS = new Set(["ask", "docs", "eval"]);

export function parseHash(raw) {
  const clean = (raw || "").replace(/^#/, "");
  const [pathPart, queryPart] = clean.split("?");
  const qs = new URLSearchParams(queryPart || "");
  const qKb = qs.get("kb");
  if (qKb === "benchmark" || qKb === "playground") {
    state.kb = qKb;
    localStorage.setItem(KB_KEY, qKb);
  }
  const parts = (pathPart || "").split("/").filter(Boolean);
  if (parts[0] === "docs") return { name: "docs", params: {}, kbLocked: false };
  if (parts[0] === "eval") {
    if (parts[1] && parts[2]) {
      return { name: "diagnosis", params: { runId: decodeURIComponent(parts[1]), qid: decodeURIComponent(parts[2]) }, kbLocked: true };
    }
    if (parts[1]) return { name: "diagnosis", params: { runId: decodeURIComponent(parts[1]) }, kbLocked: true };
    return { name: "eval", params: {}, kbLocked: true };
  }
  return { name: "ask", params: {}, kbLocked: false, unknown: !KNOWN_PATHS.has(parts[0] || "") };
}

export function effectiveKb() {
  return state.route.kbLocked ? "benchmark" : state.kb;
}

export function setKb(kb) {
  if (state.route.kbLocked || (kb !== "benchmark" && kb !== "playground")) return;
  if (kb === state.kb) return;
  state.kb = kb;
  localStorage.setItem(KB_KEY, kb);
  renderTopbar();
  if (el.main._viewUpdate) el.main._viewUpdate(buildCtx());
  else routeNow();
}

export function navigate(hash) {
  window.location.hash = hash;
}

function renderKbSwitch() {
  const locked = state.route.kbLocked;
  el["kb-switch"].classList.toggle("is-locked", locked);
  el["kb-benchmark"].disabled = locked;
  el["kb-playground"].disabled = locked;
  if (locked) {
    el["kb-benchmark"].textContent = M.kb.evalLocked;
    el["kb-playground"].hidden = true;
    el["kb-benchmark"].setAttribute("aria-pressed", "true");
  } else {
    el["kb-benchmark"].textContent = M.kb.benchmark;
    el["kb-playground"].hidden = false;
    el["kb-playground"].textContent = M.kb.playground;
    el["kb-benchmark"].setAttribute("aria-pressed", String(state.kb === "benchmark"));
    el["kb-playground"].setAttribute("aria-pressed", String(state.kb === "playground"));
  }
}

function setBadge(b, tone, text, title, busy) {
  b.className = "pill tone-" + tone;
  b.title = title || "";
  mount(b, busy ? h("span", { class: "spinner spinner-sm", "aria-hidden": "true" }) : null, text);
}

function renderIndexBadge() {
  const b = el["index-badge"];
  const kbs = state.status && state.status.kbs;
  const info = kbs && kbs[effectiveKb()];
  if (!info) {
    setBadge(b, "muted", M.indexState.unloaded, "", false);
    b.disabled = true;
    return;
  }
  const st = state.rebuilding ? "loading" : info.index_state;
  b.disabled = state.rebuilding || !(st === "unloaded" || st === "stale" || st === "failed");
  if (st === "ready") setBadge(b, "ok", "✓ " + M.indexState.ready(fmtInt(info.chunk_count)), M.indexState.titleReady, false);
  else if (st === "loading") setBadge(b, "info", M.indexState.loading, M.indexState.titleLoading, true);
  else if (st === "stale") setBadge(b, "warn", "⚠ " + M.indexState.stale, M.indexState.titleStale, false);
  else if (st === "failed") setBadge(b, "error", "✕ " + M.indexState.failed, M.indexState.titleFailed, false);
  else setBadge(b, "muted", M.indexState.unloaded, M.indexState.titleUnloaded, false);
}

function renderModeBadge() {
  const b = el["mode-badge"];
  const pop = el["mode-pop"];
  const llm = state.status && state.status.llm;
  const mode = llm ? llm.mode : "extractive";
  if (mode === "offline") {
    b.className = "pill tone-muted";
    b.textContent = M.mode.offline;
    pop.textContent = M.mode.hintOffline;
  } else if (mode === "llm") {
    b.className = "pill tone-ok";
    b.textContent = M.mode.llm(llm.model);
    pop.textContent = M.mode.hintLlm;
  } else {
    b.className = "pill tone-muted";
    b.textContent = M.mode.extractive;
    pop.textContent = M.mode.hintExtractive;
  }
}

export function renderTopbar() {
  renderKbSwitch();
  renderIndexBadge();
  renderModeBadge();
  const r = state.route.name;
  const current = r === "diagnosis" ? "eval" : r;
  for (const name of ["ask", "docs", "eval"]) {
    const link = el["nav-" + name];
    if (name === current) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  document.title = M.pageTitle(M.tabs[current] || M.tabs.ask);
}

function nextPollInterval() {
  const kbs = state.status && state.status.kbs;
  const anyLoading = kbs && Object.values(kbs).some((k) => k && k.index_state === "loading");
  const job = state.status && state.status.eval_job;
  const jobActive = job && (job.state === "running" || job.state === "cancelling");
  return anyLoading || jobActive || !state.status ? POLL_FAST : POLL_SLOW;
}

// 页面隐藏时暂停；可见后由 visibilitychange 立即补拉一次。
function schedulePoll() {
  clearTimeout(state.pollTimer);
  if (document.hidden) return;
  state.pollTimer = setTimeout(refreshStatus, nextPollInterval());
}

export async function refreshStatus() {
  try {
    state.status = await getStatus();
    el["conn-banner"].hidden = true;
  } catch (err) {
    el["conn-banner"].textContent = errText(errorCode(err));
    el["conn-banner"].hidden = false;
  }
  renderTopbar();
  if (el.main._viewUpdate) el.main._viewUpdate(buildCtx());
  schedulePoll();
}

export async function triggerRebuild(kb = effectiveKb()) {
  if (state.rebuilding) return;
  state.rebuilding = true;
  renderIndexBadge();
  try {
    await rebuildIndex(kb);
    showToast(M.indexState.rebuildDone);
  } catch (err) {
    showToast(errText(errorCode(err)));
  } finally {
    state.rebuilding = false;
    await refreshStatus();
  }
}

function buildCtx() {
  return {
    kb: effectiveKb(),
    selectedKb: state.kb,
    route: state.route,
    status: state.status,
    setKb,
    navigate,
    refreshStatus,
    triggerRebuild,
    showToast,
  };
}

const VIEW_FILES = {
  ask: "./views/ask.js",
  docs: "./views/docs.js",
  eval: "./views/eval.js",
  diagnosis: "./views/diagnosis.js",
};

let routeSeq = 0;

async function routeNow() {
  const seq = ++routeSeq;
  const route = parseHash(window.location.hash);
  if (route.unknown) {
    // 未知地址统一落到问答页，用 replace 不留无效历史记录。
    window.location.replace("#/ask");
    return;
  }
  state.route = route;
  renderTopbar();
  if (state.viewCleanup) {
    state.viewCleanup();
    state.viewCleanup = null;
  }
  el.main._viewUpdate = null;
  el.main.dataset.view = route.name;
  mount(el.main, spinner());
  window.scrollTo(0, 0);

  try {
    const mod = await import(VIEW_FILES[route.name]);
    if (seq !== routeSeq) return;
    mount(el.main);
    const handle = await mod.renderView(el.main, buildCtx());
    if (seq !== routeSeq) return;
    if (handle && typeof handle.destroy === "function") state.viewCleanup = handle.destroy;
    if (handle && typeof handle.update === "function") el.main._viewUpdate = handle.update;
  } catch (_err) {
    if (seq !== routeSeq) return;
    mount(el.main, banner("error", M.routeLoadFailed));
  }
}

function setupModePopover() {
  const pop = el["mode-pop"];
  const badgeBtn = el["mode-badge"];
  const show = (flag) => {
    pop.hidden = !flag;
    badgeBtn.setAttribute("aria-expanded", String(flag));
  };
  badgeBtn.addEventListener("mouseenter", () => show(true));
  badgeBtn.addEventListener("mouseleave", () => show(false));
  badgeBtn.addEventListener("focus", () => show(true));
  badgeBtn.addEventListener("blur", () => show(false));
  badgeBtn.addEventListener("click", () => show(pop.hidden));
  document.addEventListener("keydown", (evt) => {
    if (evt.key === "Escape" && !pop.hidden) show(false);
  });
}

function init() {
  captureElements();
  el["skip-link"].textContent = M.skipLink;
  el["brand-sub"].textContent = M.brandSub;
  el.tabs.setAttribute("aria-label", M.navLabel);
  el["kb-switch"].setAttribute("aria-label", M.kb.groupLabel);
  el["nav-ask"].textContent = M.tabs.ask;
  el["nav-docs"].textContent = M.tabs.docs;
  el["nav-eval"].textContent = M.tabs.eval;

  el["skip-link"].addEventListener("click", () => el.main.focus());
  el["kb-benchmark"].addEventListener("click", () => setKb("benchmark"));
  el["kb-playground"].addEventListener("click", () => setKb("playground"));
  el["index-badge"].addEventListener("click", () => triggerRebuild(effectiveKb()));
  setupModePopover();

  window.addEventListener("hashchange", routeNow);
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) refreshStatus();
  });

  renderTopbar();
  if (!window.location.hash) window.location.replace("#/ask");
  refreshStatus().then(routeNow);
}

init();
