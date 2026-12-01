// 统一请求层。错误只向上抛 error.code，由 messages.js 换成中文；服务端 message 不进界面。

const CSRF_HEADER = "X-Requested-With";
const CSRF_VALUE = "rag-console";
const V1 = "/api/v1";

export class ApiError extends Error {
  constructor(status, code) {
    super(code);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

export function errorCode(err) {
  return err instanceof ApiError ? err.code : "unknown";
}

// 兼容两种错误体：{"error":{"code"}} 与 FastAPI 校验失败的 {"detail":[...]}。
export function codeFromBody(status, data) {
  if (data && typeof data === "object") {
    if (data.error && typeof data.error.code === "string") return data.error.code;
    if (status === 422 && data.detail !== undefined) return "validation_error";
  }
  return "http_" + status;
}

const seg = (value) => encodeURIComponent(String(value));

function buildUrl(path, query) {
  if (!query) return path;
  const qs = new URLSearchParams();
  for (const [key, val] of Object.entries(query)) {
    if (val !== null && val !== undefined && val !== "") qs.set(key, String(val));
  }
  const text = qs.toString();
  return text ? path + "?" + text : path;
}

async function request(method, path, opts = {}) {
  const headers = { Accept: "application/json" };
  if (opts.csrf) headers[CSRF_HEADER] = CSRF_VALUE;
  let body;
  if (opts.body !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(opts.body);
  }
  let resp;
  try {
    resp = await fetch(buildUrl(path, opts.query), { method, headers, body, signal: opts.signal, cache: "no-store" });
  } catch (err) {
    if (err && err.name === "AbortError") throw err;
    throw new ApiError(0, "network");
  }
  if (resp.status === 204) return null;
  let data = null;
  try {
    data = await resp.json();
  } catch (_err) {
    data = null;
  }
  if (!resp.ok) throw new ApiError(resp.status, codeFromBody(resp.status, data));
  if (data === null) throw new ApiError(resp.status, "http_" + resp.status);
  return data;
}

export const getStatus = () => request("GET", V1 + "/status");

export const rebuildIndex = (kb) => request("POST", V1 + "/index/rebuild", { body: { kb } });

export const listDocuments = (kb, limit, offset) =>
  request("GET", V1 + "/documents", { query: { kb, limit, offset } });

export const deleteDocument = (docId, kb) =>
  request("DELETE", V1 + "/documents/" + seg(docId), { query: { kb } });

export const listDocChunks = (docId, kb, limit, offset) =>
  request("GET", V1 + "/documents/" + seg(docId) + "/chunks", { query: { kb, limit, offset } });

export const getChunk = (chunkId, kb) =>
  request("GET", V1 + "/chunks/" + seg(chunkId), { query: { kb } });

// 上传用 XHR：能拿到上传进度，并自带控制台校验请求头。
export function uploadDocument(file, kb, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", V1 + "/documents/upload");
    xhr.setRequestHeader(CSRF_HEADER, CSRF_VALUE);
    xhr.setRequestHeader("Accept", "application/json");
    xhr.responseType = "text";
    xhr.upload.onprogress = (evt) => {
      if (evt.lengthComputable && onProgress) onProgress(evt.total ? evt.loaded / evt.total : 1);
    };
    xhr.onload = () => {
      let data = null;
      try {
        data = JSON.parse(xhr.responseText);
      } catch (_err) {
        data = null;
      }
      if (xhr.status >= 200 && xhr.status < 300 && data) resolve(data);
      else reject(new ApiError(xhr.status, codeFromBody(xhr.status, data)));
    };
    xhr.onerror = () => reject(new ApiError(0, "network"));
    xhr.onabort = () => reject(new ApiError(0, "network"));
    const form = new FormData();
    form.append("file", file, file.name);
    form.append("kb", kb);
    xhr.send(form);
  });
}

export const listRuns = (limit, offset) =>
  request("GET", V1 + "/eval/runs", { query: { limit, offset } });

export const getRun = (runId) => request("GET", V1 + "/eval/runs/" + seg(runId));

export const runReport = (runId) => request("GET", V1 + "/eval/runs/" + seg(runId) + "/report");

export const verifyRun = (runId) => request("POST", V1 + "/eval/runs/" + seg(runId) + "/verify");

export const bundleUrl = (runId) => V1 + "/eval/runs/" + seg(runId) + "/bundle";

export const listRunItems = (runId, query) =>
  request("GET", V1 + "/eval/runs/" + seg(runId) + "/items", { query });

export const getRunItem = (runId, qid) =>
  request("GET", V1 + "/eval/runs/" + seg(runId) + "/items/" + seg(qid));

export const replayRunItem = (runId, qid) =>
  request("POST", V1 + "/eval/runs/" + seg(runId) + "/items/" + seg(qid) + "/replay");

export const createEvalJob = (body) =>
  request("POST", V1 + "/eval/jobs", { body, csrf: true });

export const getEvalJob = (jobId) => request("GET", V1 + "/eval/jobs/" + seg(jobId));

export const cancelEvalJob = (jobId) =>
  request("POST", V1 + "/eval/jobs/" + seg(jobId) + "/cancel", { csrf: true });
