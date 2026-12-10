"use client";

import { useState } from "react";
import { Loader2, Sparkles } from "lucide-react";
import AnswerView from "../../components/AnswerView";
import EvidencePanel from "../../components/EvidencePanel";
import { api } from "../../lib/api";
import type { AskResponse, Citation } from "../../lib/types";

export default function SynthesisPage() {
  const [focus, setFocus] = useState("");
  const [resp, setResp] = useState<AskResponse | null>(null);
  const [selected, setSelected] = useState<Citation | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function run() {
    setLoading(true);
    setError("");
    setSelected(null);
    try {
      setResp(await api.synthesis(focus.trim() || undefined));
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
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
