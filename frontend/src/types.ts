export interface Source {
  id: string;
  doc_id: string;
  source: string;
  page: number | null;
  section: string | null;
  text: string;
  score?: number;
}

export interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
  groundedness?: number;
  unsupported?: string[];
  refused?: boolean;
  latency?: Record<string, number>;
  streaming?: boolean;
  error?: boolean;
}

export interface DocInfo {
  doc_id: string;
  source: string;
  chunks: number;
}

export interface DoneEvent {
  refused: boolean;
  groundedness: number;
  unsupported: string[];
  invalid_citations: number[];
  flagged: boolean;
  latency: Record<string, number>;
}
