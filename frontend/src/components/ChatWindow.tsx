import { useEffect, useRef, useState } from "react";
import { Send } from "lucide-react";
import { streamQuery } from "../api/client";
import type { Message } from "../types";
import { MessageBubble } from "./MessageBubble";

export function ChatWindow({ docIds }: { docIds: string[] }) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const bottom = useRef<HTMLDivElement>(null);

  useEffect(() => bottom.current?.scrollIntoView({ behavior: "smooth" }), [messages]);

  const update = (id: string, patch: (m: Message) => Partial<Message>) =>
    setMessages((ms) => ms.map((m) => (m.id === id ? { ...m, ...patch(m) } : m)));

  async function send() {
    const q = input.trim();
    if (q.length < 3 || loading) return;
    setInput("");
    setLoading(true);
    const aid = crypto.randomUUID();
    setMessages((ms) => [
      ...ms,
      { id: crypto.randomUUID(), role: "user", content: q },
      { id: aid, role: "assistant", content: "", streaming: true },
    ]);
    try {
      await streamQuery(q, docIds, {
        onSources: (sources) => update(aid, () => ({ sources })),
        onToken: (t) => update(aid, (m) => ({ content: m.content + t })),
        onDone: (d) =>
          update(aid, () => ({
            streaming: false,
            refused: d.refused,
            groundedness: d.groundedness,
            unsupported: d.unsupported,
            latency: d.latency,
          })),
      });
    } catch (e) {
      update(aid, () => ({
        content: `Something went wrong: ${(e as Error).message}`,
        streaming: false,
        error: true,
      }));
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="flex min-w-0 flex-1 flex-col">
      <div className="flex-1 space-y-6 overflow-y-auto p-6">
        {messages.length === 0 && (
          <div className="mt-24 text-center text-slate-400">Upload documents, then ask anything about them.</div>
        )}
        {messages.map((m) => (
          <MessageBubble key={m.id} msg={m} />
        ))}
        <div ref={bottom} />
      </div>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          send();
        }}
        className="flex gap-2 border-t border-slate-200 p-4"
      >
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask a question about your documents…"
          maxLength={1000}
          className="flex-1 rounded-xl border border-slate-300 px-4 py-2.5 outline-none focus:border-indigo-500 focus:ring-2 focus:ring-indigo-100"
        />
        <button disabled={loading} className="rounded-xl bg-indigo-600 px-4 text-white disabled:opacity-50">
          <Send size={18} />
        </button>
      </form>
    </main>
  );
}
