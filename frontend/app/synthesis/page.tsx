"use client";

import { Loader2, Sparkles } from "lucide-react";
import AnswerView from "../../components/AnswerView";
import EvidencePanel from "../../components/EvidencePanel";
import { api } from "../../lib/api";
import type { Citation } from "../../lib/types";
import { synthesisStore, useStore } from "../../lib/store";

export default function SynthesisPage() {
  const { focus, resp, selected, loading, error } = useStore(synthesisStore);
  const setFocus = (focus: string) => synthesisStore.set({ focus });
  const setSelected = (selected: Citation | null) => synthesisStore.set({ selected });

  async function run() {
    const s = synthesisStore.get();
    if (s.loading) return;
    synthesisStore.set({ loading: true, error: "", selected: null });
    try {
      synthesisStore.set({ resp: await api.synthesis(s.focus.trim() || undefined) });
    } catch (e: any) {
      synthesisStore.set({ error: e.message });
    } finally {
      synthesisStore.set({ loading: false });
    }
  }

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Literature synthesis</h1>
          <p>Themes, recurring limitations and conflicting claims across the whole collection, each with evidence.
            Research gaps are clearly marked as AI-generated suggestions, not findings.</p>
        </div>
      </div>
      <div className="grid-2">
        <div className="stack">
          <div className="card stack">
            <input className="input" placeholder="Optional focus, e.g. “cost of graph indexing” or “multimodal retrieval”"
              value={focus} onChange={(e) => setFocus(e.target.value)} maxLength={500} />
            <div>
              <button className="btn" onClick={run} disabled={loading}>
                {loading ? <Loader2 size={16} className="spin" /> : <Sparkles size={16} />} Generate synthesis
              </button>
            </div>
          </div>
          {loading && <div className="card row muted"><Loader2 size={18} className="spin" />
            Reading every paper’s contributions and limitations, then verifying each statement…</div>}
          {error && <div className="banner bad">{error}</div>}
          {resp && !loading && <AnswerView resp={resp} active={selected?.chunk_id} onCite={setSelected} />}
        </div>
        <EvidencePanel resp={resp} selected={selected} onSelect={setSelected} />
      </div>
    </>
  );
}
