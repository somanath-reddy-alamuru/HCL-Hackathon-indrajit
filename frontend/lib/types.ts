// Mirrors backend/app/schemas.py. Keep the two in sync.
export type Route = "lookup" | "compare" | "visual" | "synthesis" | "clarify" | "not_in_collection";
export type Status =
  | "answered"
  | "insufficient_evidence"
  | "needs_clarification"
  | "not_in_collection"
  | "generation_unavailable";
export type ClaimKind = "from_paper" | "ai_interpretation" | "ai_suggestion";

export interface Paper {
  paper_id: string;
  title: string;
  authors: string;
  year: string;
  source_site: string;
  identifier: string;
  licence: string;
  filename: string;
  aliases: string[];
  num_pages: number;
  status: "pending" | "processing" | "indexed" | "failed";
  error: string | null;
  chunks: number;
  figures: number;
}

export interface Figure {
  figure_id: string;
  paper_id: string;
  kind: "figure" | "table";
  number: number;
  page: number;
  caption: string;
  vision_summary: string;
  legible: boolean;
  crop_mode: string;
}

export interface Citation {
  evidence_id: string;
  chunk_id: string;
  paper_id: string;
  paper_title: string;
  page: number;
  section: string;
  figure_id: string | null;
  quote: string;
  excerpt: string;
}

export interface Claim {
  text: string;
  kind: ClaimKind;
  citations: Citation[];
  verified: boolean;
  note: string;
}

export interface AnswerSection {
  title: string;
  claims: Claim[];
}

export interface CompareTable {
  papers: { paper_id: string; title: string; short?: string }[];
  rows: { aspect: string; cells: { paper_id: string; claim: Claim | null }[] }[];
}

export interface EvidenceItem {
  evidence_id: string;
  chunk_id: string;
  paper_id: string;
  paper_title: string;
  page: number;
  section: string;
  type: string;
  figure_id: string | null;
  text: string;
  score: number;
  suspicious: boolean;
}

export interface AskResponse {
  question: string;
  route: Route;
  status: Status;
  sections: AnswerSection[];
  table: CompareTable | null;
  missing_info: string;
  options: string[];
  evidence: EvidenceItem[];
  figure_ids: string[];
  warnings: string[];
  checks: {
    best_score: number;
    expanded: boolean;
    reranked: boolean;
    claims_total: number;
    claims_dropped: number;
    regenerated: boolean;
  };
  latency_ms: number;
}

export interface Health {
  status: string;
  llm_configured: boolean;
  model: string;
  papers_indexed: number;
  papers_total: number;
  rerank_enabled: boolean;
}
