"use client";

import { useEffect, useState } from "react";
import { Columns2, Loader2 } from "lucide-react";
import AnswerView from "../../components/AnswerView";
import EvidencePanel from "../../components/EvidencePanel";
import { api } from "../../lib/api";
import type { Citation, Paper } from "../../lib/types";
import { ASPECTS, compareStore, useStore } from "../../lib/store";

export default function ComparePage() {
  const [papers, setPapers] = useState<Paper[]>([]);
  const [loadError, setLoadError] = useState("");
  const { chosen, aspects, resp, selected, loading, error } = useStore(compareStore);
  const setChosen = (chosen: string[]) => compareStore.set({ chosen });
  const setAspects = (aspects: string[]) => compareStore.set({ aspects });
  const setSelected = (selected: Citation | null) => compareStore.set({ selected });

  useEffect(() => {
    api.papers().then((ps) => setPapers(ps.filter((p) => p.status === "indexed"))).catch((e) => setLoadError(e.message));
  }, []);

  const toggle = (list: string[], v: string, max = 99) =>
    list.includes(v) ? list.filter((x) => x !== v) : list.length >= max ? list : [...list, v];

  async function run() {
    const s = compareStore.get();
    if (s.loading) return;
    compareStore.set({ loading: true, error: "", selected: null });
    try {
      compareStore.set({ resp: await api.compare(s.chosen, s.aspects) });
    } catch (e: any) {
      compareStore.set({ error: e.message });
    } finally {
      compareStore.set({ loading: false });
    }
  }

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Compare papers</h1>
          <p>Pick 2 to 4 papers. Each cell is retrieved from that paper only and verified against an exact quote;
            missing information is shown as “not reported”, never guessed.</p>
        </div>
      </div>
      <div className="grid-2">
        <div className="stack">
          <div className="card stack">
            <div className="small muted">Papers ({chosen.length}/4)</div>
            <div className="row">
              {papers.map((p) => (
                <button key={p.paper_id} className={`chip ${chosen.includes(p.paper_id) ? "on" : ""}`}
                  onClick={() => setChosen(toggle(chosen, p.paper_id, 4))}>
                  {p.paper_id} · {p.aliases[0] || p.title.split(":")[0]}
                </button>
              ))}
              {!papers.length && <span className="muted small">No indexed papers yet.</span>}
            </div>
            <div className="small muted">Dimensions</div>
            <div className="row">
              {ASPECTS.map((a) => (
                <button key={a} className={`chip ${aspects.includes(a) ? "on" : ""}`}
                  onClick={() => setAspects(toggle(aspects, a))}>{a}</button>
              ))}
            </div>
            <div>
              <button className="btn" disabled={chosen.length < 2 || !aspects.length || loading} onClick={run}>
                {loading ? <Loader2 size={16} className="spin" /> : <Columns2 size={16} />} Compare
              </button>
            </div>
          </div>
          {loading && <div className="card row muted"><Loader2 size={18} className="spin" />
            Searching each paper for each dimension and verifying every cell…</div>}
          {loadError && <div className="banner bad">{loadError}</div>}
          {error && <div className="banner bad">{error}</div>}
          {resp && !loading && <AnswerView resp={resp} active={selected?.chunk_id} onCite={setSelected} />}
        </div>
        <EvidencePanel resp={resp} selected={selected} onSelect={setSelected} />
      </div>
    </>
  );
}
