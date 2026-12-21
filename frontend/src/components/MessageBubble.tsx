import ReactMarkdown from "react-markdown";
import { Clock } from "lucide-react";
import type { Message } from "../types";
import { CitationCard } from "./CitationCard";
import { GroundednessBadge } from "./GroundednessBadge";

export function MessageBubble({ msg }: { msg: Message }) {
  if (msg.role === "user")
    return (
      <div className="flex justify-end">
        <div className="max-w-[75%] rounded-2xl rounded-br-sm bg-indigo-600 px-4 py-2.5 text-white">
          {msg.content}
        </div>
      </div>
    );

  // only show the sources the answer actually cites
  const cited = new Set([...msg.content.matchAll(/\[(\d+)\]/g)].map((m) => +m[1]));
  const total = msg.latency ? Object.values(msg.latency).reduce((a, b) => a + b, 0) : 0;
  const finished = !msg.streaming && !msg.error;

  return (
    <div className="max-w-[85%] space-y-3">
      <div
        className={`prose prose-sm max-w-none rounded-2xl rounded-bl-sm px-4 py-3
        ${msg.error ? "bg-red-50 text-red-700" : "bg-slate-100"}`}
      >
        <ReactMarkdown>{msg.content || "…"}</ReactMarkdown>
        {msg.streaming && <span className="inline-block h-4 w-1.5 animate-pulse bg-slate-400" />}
      </div>

      {finished && msg.latency && (
        <div className="flex items-center gap-3 text-xs text-slate-500">
          {msg.refused ? (
            <span className="rounded-full bg-slate-100 px-2 py-0.5 font-medium">No answer in documents</span>
          ) : (
            msg.groundedness !== undefined && <GroundednessBadge score={msg.groundedness} />
          )}
          <span className="flex items-center gap-1">
            <Clock size={12} />
            {(total / 1000).toFixed(2)}s
          </span>
        </div>
      )}

      {finished && msg.unsupported?.length ? (
        <div className="rounded-lg border border-amber-200 bg-amber-50 p-2 text-xs text-amber-800">
          These sentences may not be supported by the documents:
          <ul className="ml-4 list-disc">
            {msg.unsupported.map((s, i) => (
              <li key={i}>{s}</li>
            ))}
          </ul>
        </div>
      ) : null}

      {msg.sources && cited.size > 0 && (
        <div className="grid gap-2">
          {msg.sources.map((s, i) => cited.has(i + 1) && <CitationCard key={s.id} n={i + 1} source={s} />)}
        </div>
      )}
    </div>
  );
}
