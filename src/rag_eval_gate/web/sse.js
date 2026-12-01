// POST 流式问答的 SSE 解析：hits -> meta -> token* -> done | error。
import { ApiError, codeFromBody } from "./api.js";

const FRAME_END = /\r\n\r\n|\n\n/;

function parseFrame(frame) {
  let name = "message";
  const data = [];
  for (const line of frame.split(/\r\n|\n|\r/)) {
    if (!line || line.startsWith(":")) continue;
    const cut = line.indexOf(":");
    const field = cut === -1 ? line : line.slice(0, cut);
    let value = cut === -1 ? "" : line.slice(cut + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "event") name = value;
    else if (field === "data") data.push(value);
  }
  if (!data.length) return null;
  try {
    return { name, data: JSON.parse(data.join("\n")) };
  } catch (_err) {
    return null;
  }
}

// handlers: { hits, meta, token, done, error }。
// 请求被中止时抛 AbortError；HTTP 级失败或流没有正常收尾时抛 ApiError。
export async function streamAsk(payload, handlers, signal) {
  let resp;
  try {
    resp = await fetch("/api/v1/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify({ ...payload, stream: true }),
      signal,
      cache: "no-store",
    });
  } catch (err) {
    if (err && err.name === "AbortError") throw err;
    throw new ApiError(0, "network");
  }
  if (!resp.ok) {
    let data = null;
    try {
      data = await resp.json();
    } catch (_err) {
      data = null;
    }
    throw new ApiError(resp.status, codeFromBody(resp.status, data));
  }
  if (!resp.body) throw new ApiError(resp.status, "stream_error");

  const reader = resp.body.getReader();
  // stream: true 让被分片截断的多字节字符留到下一片再解码。
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let finished = false;

  const dispatch = (frame) => {
    const evt = parseFrame(frame);
    if (!evt) return;
    if (evt.name === "done" || evt.name === "error") finished = true;
    const fn = handlers[evt.name];
    if (typeof fn === "function") fn(evt.data);
  };
  const drain = () => {
    for (;;) {
      const hit = FRAME_END.exec(buffer);
      if (!hit) return;
      const frame = buffer.slice(0, hit.index);
      buffer = buffer.slice(hit.index + hit[0].length);
      dispatch(frame);
    }
  };

  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      drain();
    }
    buffer += decoder.decode();
    drain();
    if (buffer.trim()) dispatch(buffer);
  } catch (err) {
    if (err && err.name === "AbortError") throw err;
    if (err instanceof ApiError) throw err;
    if (!finished) throw new ApiError(0, "network");
  }
  if (!finished) throw new ApiError(0, "stream_error");
}
