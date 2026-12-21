import { useEffect, useRef, useState } from "react";
import { Loader2, Trash2, Upload } from "lucide-react";
import { deleteDocument, listDocuments, uploadDocument } from "../api/client";
import type { DocInfo } from "../types";

export function DocumentPanel({
  selected,
  setSelected,
}: {
  selected: string[];
  setSelected: (ids: string[]) => void;
}) {
  const [docs, setDocs] = useState<DocInfo[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const input = useRef<HTMLInputElement>(null);

  const refresh = () =>
    listDocuments()
      .then(setDocs)
      .catch((e: Error) => setError(e.message));
  useEffect(() => {
    refresh();
  }, []);

  async function onFiles(files: FileList | null) {
    if (!files?.length) return;
    setBusy(true);
    setError("");
    try {
      for (const f of Array.from(files)) await uploadDocument(f);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      await refresh();
      setBusy(false);
      if (input.current) input.current.value = ""; // allow re-selecting the same file
    }
  }

  async function remove(id: string) {
    try {
      await deleteDocument(id);
      setSelected(selected.filter((x) => x !== id));
      await refresh();
    } catch (e) {
      setError((e as Error).message);
    }
  }

  const toggle = (id: string) =>
    setSelected(selected.includes(id) ? selected.filter((x) => x !== id) : [...selected, id]);

  return (
    <aside className="flex w-72 shrink-0 flex-col border-r border-slate-200 bg-slate-50 p-4">
      <h2 className="mb-3 text-sm font-semibold text-slate-700">Documents</h2>
      <button
        onClick={() => input.current?.click()}
        disabled={busy}
        className="mb-4 flex items-center justify-center gap-2 rounded-lg border-2 border-dashed border-slate-300 py-6 text-sm text-slate-500 hover:border-indigo-400 disabled:opacity-60"
      >
        {busy ? <Loader2 className="animate-spin" size={16} /> : <Upload size={16} />}
        {busy ? "Processing…" : "Upload PDF / MD / TXT"}
      </button>
      <input
        ref={input}
        type="file"
        multiple
        hidden
        accept=".pdf,.md,.markdown,.txt"
        onChange={(e) => onFiles(e.target.files)}
      />
      {error && <p className="mb-2 text-xs text-red-600">{error}</p>}
      <p className="mb-2 text-xs text-slate-400">
        {selected.length ? `Searching ${selected.length} selected` : "Searching all documents"}
      </p>
      <ul className="space-y-1 overflow-y-auto">
        {docs.map((d) => (
          <li key={d.doc_id} className="group flex items-center rounded hover:bg-white">
            <label className="flex min-w-0 flex-1 cursor-pointer items-center gap-2 px-2 py-1.5 text-sm">
              <input type="checkbox" checked={selected.includes(d.doc_id)} onChange={() => toggle(d.doc_id)} />
              <span className="truncate">{d.source}</span>
              <span className="ml-auto text-xs text-slate-400" title="chunks">
                {d.chunks}
              </span>
            </label>
            <button
              onClick={() => remove(d.doc_id)}
              title="Delete document"
              className="px-2 text-slate-300 opacity-0 hover:text-red-600 group-hover:opacity-100"
            >
              <Trash2 size={14} />
            </button>
          </li>
        ))}
      </ul>
    </aside>
  );
}
