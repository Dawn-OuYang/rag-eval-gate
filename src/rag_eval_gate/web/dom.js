// 全站 DOM 构建与小工具。节点一律经 createElement / createElementNS 创建，文字一律走文本节点。
import { M } from "./messages.js";

const DIRECT_PROPS = new Set(["value", "checked", "disabled", "selected", "open", "hidden"]);
const BANNER_ICONS = { info: "ℹ", warn: "⚠", error: "✕", ok: "✓", muted: "·" };

function appendChild(parent, child) {
  if (child === null || child === undefined || child === false) return;
  if (Array.isArray(child)) {
    child.forEach((item) => appendChild(parent, item));
    return;
  }
  parent.appendChild(child instanceof Node ? child : document.createTextNode(String(child)));
}

function applyProps(el, props) {
  if (!props) return;
  for (const [key, val] of Object.entries(props)) {
    if (val === null || val === undefined) continue;
    if (key === "class") el.setAttribute("class", val);
    else if (key === "dataset") Object.assign(el.dataset, val);
    else if (key.startsWith("on") && typeof val === "function") el.addEventListener(key.slice(2), val);
    else if (key.startsWith("aria-")) el.setAttribute(key, String(val));
    else if (DIRECT_PROPS.has(key) && key in el) el[key] = val;
    else if (val === true) el.setAttribute(key, "");
    else if (val !== false) el.setAttribute(key, String(val));
  }
}

// 先挂子节点再设属性，这样 select 的 value 能选中已存在的 option。
export function h(tag, props, ...children) {
  const el = document.createElement(tag);
  appendChild(el, children);
  applyProps(el, props);
  return el;
}

let svgNs = null;

function svgNamespace() {
  if (!svgNs) {
    const probe = document.getElementById("svg-ns-probe");
    if (!probe) throw new Error("svg-ns-probe missing");
    svgNs = probe.namespaceURI;
  }
  return svgNs;
}

export function s(tag, attrs, ...children) {
  const el = document.createElementNS(svgNamespace(), tag);
  appendChild(el, children);
  applyProps(el, attrs);
  return el;
}

export function mount(node, ...children) {
  node.replaceChildren();
  appendChild(node, children);
  return node;
}

export function sleep(ms) {
  return new Promise((resolve) => { setTimeout(resolve, ms); });
}

export function isNum(v) {
  return typeof v === "number" && Number.isFinite(v);
}

export function fmtInt(v) {
  return isNum(v) ? v.toLocaleString("zh-CN") : M.common.dash;
}

export function fmtFixed(v, digits = 4) {
  return isNum(v) ? v.toFixed(digits) : M.common.dash;
}

export function fmtMs(v) {
  if (!isNum(v)) return M.common.dash;
  return v >= 1000 ? (v / 1000).toFixed(1) + "s" : Math.round(v) + "ms";
}

// 后端有两种时间写法：20261128T040508Z 与 2026-11-28T04:05:08Z，统一按本地时间显示。
function parseStamp(raw) {
  if (!raw) return null;
  const m = /^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z$/.exec(String(raw));
  const date = m ? new Date(Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4], +m[5], +m[6])) : new Date(String(raw));
  return Number.isNaN(date.getTime()) ? null : date;
}

const pad2 = (n) => String(n).padStart(2, "0");

export function fmtDate(raw) {
  const date = parseStamp(raw);
  if (!date) return raw ? String(raw) : M.common.dash;
  return `${date.getFullYear()}-${pad2(date.getMonth() + 1)}-${pad2(date.getDate())}`;
}

export function fmtTime(raw) {
  const date = parseStamp(raw);
  if (!date) return raw ? String(raw) : M.common.dash;
  return `${fmtDate(raw)} ${pad2(date.getHours())}:${pad2(date.getMinutes())}`;
}

// opts.busy：按钮内显示转圈并禁用，用于验签、删除、重放等需要等待的操作。
export function btn(label, onclick, opts = {}) {
  return h("button", {
    type: "button",
    class: "btn" + (opts.kind ? " " + opts.kind : ""),
    onclick,
    disabled: opts.disabled || opts.busy ? true : undefined,
    title: opts.title,
    "aria-label": opts.ariaLabel,
    "aria-busy": opts.busy ? "true" : undefined,
  }, opts.busy ? h("span", { class: "spinner spinner-sm", "aria-hidden": "true" }) : null, label);
}

export function badge(tone, text, opts = {}) {
  return h("span", { class: "badge tone-" + tone, title: opts.title }, text);
}

export function banner(tone, text, ...actions) {
  const acts = actions.filter(Boolean);
  return h("div", { class: "banner banner-" + tone, role: tone === "error" ? "alert" : "status" },
    h("span", { class: "banner-icon", "aria-hidden": "true" }, BANNER_ICONS[tone] || BANNER_ICONS.info),
    h("span", { class: "banner-text" }, text),
    acts.length ? h("span", { class: "banner-actions" }, acts) : null);
}

export function spinner(text) {
  return h("p", { class: "loading", role: "status" },
    h("span", { class: "spinner", "aria-hidden": "true" }), text || M.common.loading);
}

// 空态：一行说明 + 可选操作，居中展示。
export function emptyState(text, ...actions) {
  const acts = actions.filter(Boolean);
  return h("div", { class: "empty-state" },
    h("p", { class: "empty-text" }, text),
    acts.length ? h("div", { class: "row-gap empty-actions" }, acts) : null);
}

export function skeleton(lines = 3) {
  const rows = Array.from({ length: lines }, () => h("div", { class: "skeleton-line" }));
  return h("div", { class: "skeleton", role: "status", "aria-label": M.common.loading }, rows);
}

export function pager({ offset, limit, total, unit, onChange }) {
  if (total <= limit) return null;
  const page = Math.floor(offset / limit) + 1;
  const pages = Math.max(1, Math.ceil(total / limit));
  return h("nav", { class: "pager", "aria-label": M.common.pagerLabel },
    btn(M.common.prev, () => onChange(Math.max(0, offset - limit)), { kind: "btn-sm", disabled: offset <= 0 }),
    h("span", { class: "pager-info" }, M.common.pageInfo(page, pages, fmtInt(total), unit)),
    btn(M.common.next, () => onChange(offset + limit), { kind: "btn-sm", disabled: offset + limit >= total }));
}

// 打开原生模态弹窗：可指定默认焦点；关闭后把焦点还给触发元素。已打开时不重复打开。
export function openModal(dialog, opts = {}) {
  if (dialog.open) return;
  const opener = opts.returnTo || document.activeElement;
  const onClose = () => {
    dialog.removeEventListener("close", onClose);
    if (opts.onClose) opts.onClose(dialog.returnValue);
    if (opener && opener.isConnected && typeof opener.focus === "function") opener.focus();
  };
  dialog.addEventListener("close", onClose);
  dialog.showModal();
  if (opts.focus) opts.focus.focus();
}
