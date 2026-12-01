// 文档管理页：基准库只读保护、演示库多文件上传排队与合并重建、删除二次确认、切片抽屉。
import {
  deleteDocument, errorCode, listDocChunks, listDocuments, rebuildIndex, uploadDocument,
} from "../api.js";
import {
  badge, banner, btn, emptyState, fmtInt, fmtTime, h, mount, openModal, pager, skeleton, sleep,
} from "../dom.js";
import { M, errText } from "../messages.js";

const ALLOWED_EXT = new Set([".pdf", ".md", ".txt"]);
const LIST_LIMIT = 50;
const CHUNK_LIMIT = 30;
const REBUILD_TRIES = 3;
// 进行中的状态带转圈；uploaded 表示已入库、等待本批统一重建。
const BUSY_STATES = new Set(["uploading", "parsing", "rebuilding"]);
// 文件本身的问题：原样重试必然再失败，只给“移除”。
const FINAL_CODES = new Set([
  "unsupported_type", "file_too_large", "too_many_pages", "bad_file_signature", "pdf_encrypted", "pdf_unreadable",
  "pdf_no_text", "pdf_garbled", "bad_encoding", "empty_document", "duplicate_document", "bad_request", "kb_readonly",
]);

function fileExt(name) {
  const idx = String(name || "").lastIndexOf(".");
  return idx >= 0 ? name.slice(idx).toLowerCase() : "";
}

let rowSeq = 0;

// 409 rebuild_busy 不算失败：等一会儿自动再试，最多 REBUILD_TRIES 次。返回 null 表示成功，否则返回错误码。
async function rebuildWithRetry(onRetry) {
  for (let attempt = 1; ; attempt++) {
    try {
      await rebuildIndex("playground");
      return null;
    } catch (err) {
      const code = errorCode(err);
      if (code !== "rebuild_busy" || attempt >= REBUILD_TRIES) return code;
      if (onRetry) onRetry(attempt);
      await sleep(900 * attempt);
    }
  }
}

export function renderView(root, initialCtx) {
  let ctx = initialCtx;
  let offset = 0;
  let listData = null;
  let loadingList = true;
  let listError = null;
  let queue = [];
  let queueRunning = false;
  let deletingId = null;
  let listSeq = 0;

  const topArea = h("div", { class: "stack-sm" });
  const queueCard = h("section", { class: "card stack-sm", hidden: true });
  const listCard = h("section", { class: "card stack-sm" });

  // 切片抽屉：原生 <dialog>，自带焦点锁与 Esc 关闭；点遮罩关闭。
  const drawerTitle = h("h2", { id: "drawer-title", class: "section-title" }, M.docs.drawerTitle);
  const drawerMeta = h("div", { class: "muted txt-sm" });
  const drawerBody = h("div", { class: "drawer-body", tabindex: "-1" });
  const drawerClose = btn(M.common.close, () => drawerDlg.close(), { kind: "btn-sm" });
  const drawerDlg = h("dialog", { class: "drawer", "aria-labelledby": "drawer-title" },
    h("div", { class: "drawer-inner" },
      h("div", { class: "drawer-head" }, h("div", { class: "stack-xs" }, drawerTitle, drawerMeta), drawerClose),
      drawerBody));
  drawerDlg.addEventListener("click", (evt) => {
    if (evt.target === drawerDlg) drawerDlg.close();
  });

  // 删除确认弹窗（默认焦点落在“取消”）
  const delBody = h("p", { class: "m-0" });
  const delCancel = btn(M.common.cancel, () => delDialog.close("cancel"));
  const delConfirm = btn(M.docs.deleteConfirm, () => delDialog.close("confirm"), { kind: "btn-danger" });
  const delDialog = h("dialog", { class: "modal", "aria-labelledby": "del-dlg-title" },
    h("h2", { id: "del-dlg-title" }, M.docs.deleteTitle),
    delBody,
    h("div", { class: "modal-actions" }, delCancel, delConfirm));

  mount(root, h("div", { class: "stack" }, topArea, queueCard, listCard, drawerDlg, delDialog));

  async function loadChunks(doc, chunkOffset) {
    mount(drawerBody, skeleton(5));
    try {
      const res = await listDocChunks(doc.doc_id, ctx.kb, CHUNK_LIMIT, chunkOffset);
      drawerMeta.textContent = M.docs.drawerCount(fmtInt(res.total));
      const cards = res.items.map((c) => h("article", { class: "chunk-box" },
        h("div", { class: "spread muted txt-sm mb-4" },
          h("span", { class: "fw-6" }, c.heading_path || doc.title),
          h("span", { class: "mono" }, `${M.docs.chunkOrd(c.ord, c.n_chars)} · ${c.chunk_id}`)),
        h("pre", { class: "pre-wrap" }, c.text)));
      mount(drawerBody, cards, pager({
        offset: chunkOffset, limit: CHUNK_LIMIT, total: res.total, unit: M.common.chunksUnit,
        onChange: (nextOff) => { loadChunks(doc, nextOff); drawerBody.scrollTop = 0; drawerBody.focus(); },
      }));
    } catch (err) {
      mount(drawerBody, banner("error", errText(errorCode(err)),
        btn(M.common.retry, () => loadChunks(doc, chunkOffset), { kind: "btn-sm" })));
    }
  }

  function openChunkDrawer(doc, opener) {
    drawerTitle.textContent = doc.title;
    drawerMeta.textContent = "";
    openModal(drawerDlg, { focus: drawerClose, returnTo: opener });
    loadChunks(doc, 0);
  }

  function maxUploadBytes() {
    return (ctx.status && ctx.status.limits && ctx.status.limits.max_upload_bytes) || 20971520;
  }

  function enqueueFiles(files) {
    if (ctx.kb !== "playground") return;
    for (const file of Array.from(files || [])) {
      const row = { id: ++rowSeq, file, state: "queued", msg: M.docs.stateQueued, res: null, code: null };
      const bad = !ALLOWED_EXT.has(fileExt(file.name)) ? "unsupported_type" : file.size > maxUploadBytes() ? "file_too_large" : null;
      if (bad) Object.assign(row, { state: "failed", code: bad, msg: errText(bad) });
      queue.push(row);
    }
    renderQueue();
    runUploadQueue();
  }

  async function uploadOne(item) {
    item.state = "uploading";
    item.msg = M.docs.stateUploading(0);
    renderQueue();
    try {
      item.res = await uploadDocument(item.file, "playground", (r) => {
        if (r >= 1) { item.state = "parsing"; item.msg = M.docs.stateParsing; }
        else item.msg = M.docs.stateUploading(Math.round(r * 100));
        renderQueue();
      });
      item.state = "uploaded";
      item.msg = M.docs.stateUploaded(item.res.n_chunks);
    } catch (err) {
      item.state = "failed";
      item.code = errorCode(err);
      item.msg = errText(item.code);
    }
    renderQueue();
  }

  async function rebuildBatch(batch) {
    for (const it of batch) { it.state = "rebuilding"; it.msg = M.docs.stateRebuilding; }
    renderQueue();
    const code = await rebuildWithRetry((n) => {
      for (const it of batch) it.msg = M.docs.stateRebuildRetry(n);
      renderQueue();
    });
    for (const it of batch) {
      if (code) { it.state = "failed"; it.code = code; it.msg = errText(code); }
      else { it.state = "ready"; it.msg = M.docs.stateReady(it.res.n_chunks, it.res.n_pages, it.res.empty_pages); }
    }
    renderQueue();
  }

  // 串行上传所有排队文件，整批传完只重建一次索引。重建期间新入队或点了“重试”的文件
  // 会在下一轮接着处理，直到队列里没有 queued / uploaded 项为止，不会被落下。
  async function runUploadQueue() {
    if (queueRunning) return;
    queueRunning = true;
    try {
      for (;;) {
        for (let item = queue.find((it) => it.state === "queued"); item; item = queue.find((it) => it.state === "queued")) {
          await uploadOne(item);
        }
        const batch = queue.filter((it) => it.state === "uploaded");
        if (!batch.length) break;
        await rebuildBatch(batch);
        await ctx.refreshStatus();
        await fetchDocs();
      }
    } finally {
      queueRunning = false;
      renderQueue();
    }
  }

  // 已上传成功、只是重建失败的文件：重试时只重建，避免重新上传撞上 duplicate_document。
  function retryRow(it) {
    it.code = null;
    if (it.res) { it.state = "uploaded"; it.msg = M.docs.stateUploaded(it.res.n_chunks); }
    else { it.state = "queued"; it.msg = M.docs.stateQueued; }
    renderQueue();
    runUploadQueue();
  }

  function stateBadge(it) {
    const tone = it.state === "ready" ? "ok" : it.state === "failed" ? "error"
      : it.state === "queued" || it.state === "uploaded" ? "muted" : "info";
    if (!BUSY_STATES.has(it.state)) return badge(tone, (it.state === "ready" ? "✓ " : it.state === "failed" ? "✕ " : "") + it.msg);
    return h("span", { class: "badge tone-" + tone }, h("span", { class: "spinner spinner-sm", "aria-hidden": "true" }), it.msg);
  }

  function renderQueue() {
    if (!queue.length || ctx.kb !== "playground") { queueCard.hidden = true; return; }
    queueCard.hidden = false;
    const rows = queue.map((it) => h("div", { class: "queue-row is-" + it.state },
      h("div", { class: "queue-main" },
        h("span", { class: "mono fw-6 queue-name", title: it.file.name }, it.file.name),
        stateBadge(it)),
      h("div", { class: "row-gap" },
        it.state === "ready" ? btn(M.docs.tryAsk, () => ctx.navigate("#/ask?kb=playground"), { kind: "btn-primary btn-sm" }) : null,
        it.state === "failed" && !FINAL_CODES.has(it.code)
          ? btn(it.res ? M.docs.rebuildBtn : M.common.retry, () => retryRow(it), { kind: "btn-sm" }) : null,
        it.state === "failed" || it.state === "ready" ? btn(M.docs.removeRow, () => {
          queue = queue.filter((q) => q.id !== it.id);
          renderQueue();
        }, { kind: "btn-sm btn-ghost" }) : null)));
    mount(queueCard, h("h2", { class: "section-title" }, M.docs.queueTitle),
      h("div", { class: "queue-list", "aria-live": "polite" }, rows));
  }

  function renderTopArea() {
    if (ctx.kb === "benchmark") {
      mount(topArea,
        banner("info", M.docs.benchBanner,
          btn(M.docs.switchPlayground, () => ctx.setKb("playground"), { kind: "btn-primary btn-sm" })),
        h("div", { class: "card spread" },
          badge("muted", M.kb.benchmarkBadge),
          btn(M.docs.uploadDisabledBtn, null, { disabled: true })));
      return;
    }
    const fileInput = h("input", {
      type: "file", multiple: true, accept: ".pdf,.md,.txt", class: "file-input-hidden",
      tabindex: "-1", "aria-hidden": "true",
      onchange: () => { enqueueFiles(fileInput.files); fileInput.value = ""; },
    });
    const pgInfo = ctx.status && ctx.status.kbs && ctx.status.kbs.playground;
    const hasDocs = Boolean((listData && listData.total > 0) || (pgInfo && pgInfo.doc_count > 0));
    const zone = h("div", {
      class: "dropzone" + (hasDocs ? " is-compact" : ""),
      ondragover: (e) => { e.preventDefault(); zone.classList.add("is-over"); },
      ondragleave: (e) => { if (!zone.contains(e.relatedTarget)) zone.classList.remove("is-over"); },
      ondrop: (e) => { e.preventDefault(); zone.classList.remove("is-over"); enqueueFiles(e.dataTransfer.files); },
    },
    fileInput,
    h("div", { class: "dropzone-text" },
      h("p", { class: "fw-6 m-0" }, hasDocs ? M.docs.dropTitleMore : M.docs.dropTitle),
      h("p", { class: "muted m-0 txt-md" }, M.docs.dropHint)),
    btn(M.docs.chooseFiles, () => fileInput.click(), { kind: "btn-primary" }));
    mount(topArea, zone);
  }

  async function afterDelete() {
    const code = await rebuildWithRetry(null);
    ctx.showToast(code ? errText(code) : M.indexState.rebuildDone);
  }

  function confirmDelete(doc, triggerBtn) {
    delBody.textContent = M.docs.deleteBody(doc.title, doc.n_chunks);
    delDialog.returnValue = "cancel";
    openModal(delDialog, {
      focus: delCancel,
      returnTo: triggerBtn,
      async onClose(val) {
        if (val !== "confirm") return;
        deletingId = doc.doc_id;
        renderList();
        let deleted = false;
        try {
          await deleteDocument(doc.doc_id, "playground");
          deleted = true;
          ctx.showToast(M.docs.deletedMsg);
        } catch (err) {
          ctx.showToast(errText(errorCode(err)));
        }
        deletingId = null;
        if (deleted) await afterDelete();
        await ctx.refreshStatus();
        await fetchDocs();
      },
    });
  }

  function docRow(doc, isBench) {
    const busy = deletingId === doc.doc_id;
    return h("tr", { class: busy ? "is-busy" : null },
      h("td", {}, h("button", {
        type: "button", class: "link-btn", onclick: (e) => openChunkDrawer(doc, e.currentTarget),
      }, doc.title)),
      h("td", {}, badge("muted", (doc.source_type || "md").toUpperCase())),
      h("td", { class: "mono txt-sm cell-clip", title: doc.source_path }, doc.source_path),
      h("td", { class: "num" }, fmtInt(doc.n_chunks)),
      h("td", { class: "mono txt-sm nowrap" }, fmtTime(doc.created_at)),
      isBench ? null : h("td", {}, btn(busy ? M.docs.deleting : M.docs.deleteBtn,
        (e) => confirmDelete(doc, e.currentTarget), { kind: "btn-sm btn-danger-ghost", busy, disabled: Boolean(deletingId) })));
  }

  function renderList() {
    const isBench = ctx.kb === "benchmark";
    const title = h("div", { class: "stack-xs" },
      h("div", { class: "eyebrow" }, M.docs.archiveEyebrow),
      h("h2", { class: "section-title" },
        M.docs.listTitle(isBench, listData && !loadingList ? fmtInt(listData.total) : M.common.dash)));
    if (loadingList && !listData) { mount(listCard, title, skeleton(5)); return; }
    if (listError) {
      mount(listCard, title, banner("error", M.docs.listFailed, btn(M.common.retry, fetchDocs, { kind: "btn-sm" })));
      return;
    }
    const items = (listData && listData.items) || [];
    if (!items.length) {
      mount(listCard, title, emptyState(isBench ? M.docs.emptyBench : M.docs.emptyPlayground));
      return;
    }
    const table = h("div", { class: "table-wrap" + (loadingList ? " is-loading" : "") }, h("table", {},
      h("thead", {}, h("tr", {},
        h("th", {}, M.docs.colTitle),
        h("th", {}, M.docs.colType),
        h("th", {}, M.docs.colPath),
        h("th", { class: "num" }, M.docs.colChunks),
        h("th", {}, M.docs.colTime),
        isBench ? null : h("th", {}, M.docs.colActions))),
      h("tbody", {}, items.map((doc) => docRow(doc, isBench)))));
    mount(listCard, title, table, pager({
      offset, limit: LIST_LIMIT, total: listData.total, unit: M.common.docsUnit,
      onChange: (nextOff) => { offset = nextOff; fetchDocs(); },
    }));
  }

  // 只采用最后一次请求的结果，避免快速切库或翻页时旧响应覆盖新列表。
  async function fetchDocs() {
    const seq = ++listSeq;
    const kb = ctx.kb;
    loadingList = true;
    listError = null;
    renderList();
    try {
      const res = await listDocuments(kb, LIST_LIMIT, offset);
      if (seq !== listSeq) return;
      listData = res;
    } catch (err) {
      if (seq !== listSeq) return;
      listError = errorCode(err);
    }
    loadingList = false;
    renderTopArea();
    renderList();
  }

  renderTopArea();
  renderQueue();
  fetchDocs();

  return {
    update(newCtx) {
      const kbChanged = newCtx.kb !== ctx.kb;
      ctx = newCtx;
      if (kbChanged) {
        // 上传队列固定写入演示库，切库只隐藏队列、不打断进行中的上传与重建。
        offset = 0;
        listData = null;
        renderTopArea();
        renderQueue();
        fetchDocs();
      }
    },
    destroy() {
      if (drawerDlg.open) drawerDlg.close();
      if (delDialog.open) delDialog.close("cancel");
    },
  };
}
