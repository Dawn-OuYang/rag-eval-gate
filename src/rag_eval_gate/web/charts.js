// 手写 SVG 横向条形图：每行一个策略，数值直接写在条形右侧，可选一条门槛虚线。
import { h, isNum, s } from "./dom.js";
import { M } from "./messages.js";

const WIDTH = 380;
const LABEL_W = 104;
const VALUE_W = 82;
const BAR_W = WIDTH - LABEL_W - VALUE_W;
const ROW_H = 28;
const TOP = 22;
const BOTTOM = 6;
const BAR_H = 16;

function ratio(value, max, log) {
  if (!isNum(value) || value <= 0 || !(max > 0)) return 0;
  if (!log) return Math.min(1, value / max);
  const top = Math.log10(Math.max(max, 10));
  return Math.min(1, Math.max(0.02, Math.log10(Math.max(value, 1)) / top));
}

// opts: { title, summary, rows: [{ label, value, fail, pass }], max, log, threshold, thresholdLabel, format }
// fail 为 true 的行画红条并在数值后加 ✕；pass 为 true 的行画绿条；不传 threshold 就不画门槛线。
export function barChart(opts) {
  const rows = opts.rows || [];
  const format = opts.format || String;
  const values = rows.map((row) => row.value).filter(isNum);
  const max = opts.max || Math.max(1, ...values);
  const height = TOP + rows.length * ROW_H + BOTTOM;
  const svg = s("svg", {
    class: "chart-svg",
    viewBox: `0 0 ${WIDTH} ${height}`,
    role: "img",
    "aria-label": opts.summary || opts.title,
  });
  rows.forEach((row, i) => {
    const y = TOP + i * ROW_H;
    const has = isNum(row.value);
    const width = Math.round(ratio(row.value, max, opts.log) * BAR_W * 10) / 10;
    const barY = y + (ROW_H - BAR_H) / 2 - 2;
    const toneCls = row.fail ? " is-fail" : row.pass ? " is-pass" : "";
    svg.appendChild(s("text", { class: "chart-label", x: LABEL_W - 8, y: barY + 12, "text-anchor": "end" }, row.label));
    svg.appendChild(s("rect", { class: "chart-track", x: LABEL_W, y: barY, width: BAR_W, height: BAR_H, rx: 2 }));
    if (has && width > 0) {
      svg.appendChild(s("rect", {
        class: "chart-bar" + toneCls,
        x: LABEL_W, y: barY, width, height: BAR_H, rx: 2,
      }));
    }
    const text = has ? format(row.value) + (row.fail ? " ✕" : "") : M.common.dash;
    svg.appendChild(s("text", {
      class: "chart-value" + (row.fail ? " is-fail" : ""), x: LABEL_W + BAR_W + 6, y: barY + 12,
    }, text));
  });
  if (isNum(opts.threshold)) {
    const x = Math.round((LABEL_W + ratio(opts.threshold, max, opts.log) * BAR_W) * 10) / 10;
    // 标签靠近右端时改为右对齐，避免文字被裁掉。
    const anchor = x > LABEL_W + BAR_W - 30 ? "end" : x < LABEL_W + 30 ? "start" : "middle";
    svg.appendChild(s("line", { class: "chart-th", x1: x, x2: x, y1: TOP - 4, y2: height - BOTTOM }));
    svg.appendChild(s("text", { class: "chart-th-label", x, y: 13, "text-anchor": anchor }, opts.thresholdLabel || ""));
  }
  return h("figure", { class: "chart" }, h("figcaption", { class: "chart-title" }, opts.title), svg);
}
