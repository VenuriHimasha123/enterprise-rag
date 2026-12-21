import { AlertTriangle, ShieldCheck } from "lucide-react";

export function GroundednessBadge({ score }: { score: number }) {
  const ok = score >= 0.6;
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-xs font-medium
      ${ok ? "bg-emerald-50 text-emerald-700" : "bg-amber-50 text-amber-700"}`}
    >
      {ok ? <ShieldCheck size={14} /> : <AlertTriangle size={14} />}
      {ok ? "Grounded" : "Verify"} {Math.round(score * 100)}%
    </span>
  );
}
