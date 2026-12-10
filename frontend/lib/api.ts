import type { AskResponse, Figure, Health, Paper } from "./types";

export const API_URL = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/$/, "");

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, init);
  } catch {
    throw new Error("Cannot reach the ResearchIQ server. It may be waking up; try again in a minute.");
  }
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const msg = body?.error?.message || (Array.isArray(body?.detail) ? body.detail[0]?.msg : body?.detail);
    throw new Error(msg || `Request failed (${res.status})`);
  }
  return body as T;
}

const json = (data: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(data),
});

export const api = {
  health: () => request<Health>("/api/health"),
  papers: () => request<Paper[]>("/api/papers"),
  figures: (paperId: string) => request<Figure[]>(`/api/papers/${paperId}/figures`),
  card: (paperId: string) => request<Record<string, any>>(`/api/papers/${paperId}/card`),
  upload: (files: File[]) => {
    const form = new FormData();
    files.forEach((f) => form.append("files", f));
    return request<{ jobs: { paper_id: string; filename: string }[] }>("/api/papers", { method: "POST", body: form });
  },
  ask: (question: string, paper_ids?: string[]) => request<AskResponse>("/api/ask", json({ question, paper_ids })),
  compare: (paper_ids: string[], aspects?: string[]) => request<AskResponse>("/api/compare", json({ paper_ids, aspects })),
  synthesis: (focus?: string, paper_ids?: string[]) =>
    request<AskResponse>("/api/synthesis", json({ focus: focus || null, paper_ids: paper_ids?.length ? paper_ids : null })),
  evalResults: () => request<any>("/api/eval/results"),
};

export const figureUrl = (id: string) => `${API_URL}/api/figures/${id}/image`;
export const pageUrl = (paperId: string, page: number) => `${API_URL}/api/papers/${paperId}/pages/${page}/image`;
