import type { DocInfo, DoneEvent, Source } from "../types";

async function errorMessage(r: Response, fallback: string) {
  try {
    const body = await r.json();
    return typeof body.detail === "string" ? body.detail : fallback;
  } catch {
    return fallback;
  }
}

export async function uploadDocument(file: File) {
  const form = new FormData();
  form.append("file", file);
  const r = await fetch("/api/documents", { method: "POST", body: form });
  if (!r.ok) throw new Error(`${file.name}: ${await errorMessage(r, "Upload failed")}`);
  return r.json();
}

export async function listDocuments(): Promise<DocInfo[]> {
  const r = await fetch("/api/documents");
  if (!r.ok) throw new Error("Could not load documents");
  return r.json();
}

export async function deleteDocument(docId: string) {
  const r = await fetch(`/api/documents/${docId}`, { method: "DELETE" });
  if (!r.ok) throw new Error(await errorMessage(r, "Delete failed"));
}

type Handlers = {
  onSources: (s: Source[]) => void;
  onToken: (t: string) => void;
  onDone: (d: DoneEvent) => void;
};

// EventSource only supports GET; we need a POST body, so read the SSE stream via fetch + ReadableStream.
export async function streamQuery(question: string, docIds: string[], h: Handlers) {
  const r = await fetch("/api/query/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, doc_ids: docIds.length ? docIds : null }),
  });
  if (!r.ok) throw new Error(await errorMessage(r, `Request failed (${r.status})`));
  if (!r.body) throw new Error("No stream");

  const reader = r.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const events = buffer.split("\n\n"); // SSE events are separated by a blank line
    buffer = events.pop()!; // keep the incomplete tail for the next read

    for (const ev of events) {
      const type = ev.match(/^event: (.*)$/m)?.[1];
      const data = JSON.parse(ev.match(/^data: (.*)$/m)?.[1] ?? "null");
      if (type === "sources") h.onSources(data);
      else if (type === "token") h.onToken(data);
      else if (type === "done") h.onDone(data);
      else if (type === "error") throw new Error(data?.message ?? "Stream error");
    }
  }
}
