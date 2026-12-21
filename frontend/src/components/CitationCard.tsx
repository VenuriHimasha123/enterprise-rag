import { useState } from "react";
import { FileText } from "lucide-react";
import type { Source } from "../types";

export function CitationCard({ n, source }: { n: number; source: Source }) {
  const [open, setOpen] = useState(false);
  return (
    <button
      onClick={() => setOpen(!open)}
      className="w-full rounded-lg border border-slate-200 bg-white p-3 text-left transition hover:border-indigo-300"
    >
      <div className="flex items-center gap-2 text-sm">
        <span className="flex h-5 w-5 items-center justify-center rounded bg-indigo-600 text-[11px] font-bold text-white">
          {n}
        </span>
        <FileText size={14} className="text-slate-400" />
        <span className="font-medium text-slate-700">{source.source}</span>
        {source.page && <span className="text-slate-400">· p.{source.page}</span>}
      </div>
      {source.section && <p className="mt-1 text-xs text-slate-500">{source.section}</p>}
      <p className={`mt-2 whitespace-pre-line text-sm text-slate-600 ${open ? "" : "line-clamp-2"}`}>
        {source.text}
      </p>
    </button>
  );
}
