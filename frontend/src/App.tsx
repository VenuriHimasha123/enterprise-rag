import { useState } from "react";
import { ChatWindow } from "./components/ChatWindow";
import { DocumentPanel } from "./components/DocumentPanel";

export default function App() {
  const [selected, setSelected] = useState<string[]>([]);
  return (
    <div className="flex h-screen bg-white text-slate-800">
      <DocumentPanel selected={selected} setSelected={setSelected} />
      <ChatWindow docIds={selected} />
    </div>
  );
}
