"use client";

import { useEffect, useState } from "react";
import { FileText, Flag, ImageIcon } from "lucide-react";
import { figureUrl, pageUrl } from "../lib/api";
import type { AskResponse, Citation } from "../lib/types";

function Highlight({ text, quote }: { text: string; quote: string }) {
  if (!quote) return <>{text}</>;
  const probe = quote.slice(0, 60).toLowerCase();
  const at = text.toLowerCase().indexOf(probe.slice(0, 30));
  if (at < 0) return <>{text}</>;
  const end = Math.min(text.length, at + quote.length);
  return <>{text.slice(0, at)}<mark>{text.slice(at, end)}</mark>{text.slice(end)}</>;
}

export default function EvidencePanel({ resp, selected, onSelect }: {
  resp: AskResponse | null;
  selected: Citation | null;
  onSelect: (c: Citation) => void;
}) {
  const [showPage, setShowPage] = useState(false);
  useEffect(() => setShowPage(false), [selected?.chunk_id]);

  if (!resp) {
    return (
      <div className="card evidence-panel empty">
        <FileText size={28} />
        <p>Citations and source evidence appear here. Click a numbered citation to inspect the exact passage.</p>
      </div>
    );
  }
  const figureId = selected?.figure_id || (!selected ? resp.figure_ids[0] : null);

  return (
    <div className="card evidence-panel stack">
      <h3>Source evidence</h3>
      {figureId && (
        <div className="stack" style={{ gap: 8 }}>
          <div className="row small muted"><ImageIcon size={15} /> Figure used for this answer</div>
          <img className="figure-img" src={figureUrl(figureId)} alt={`Figure ${figureId}`} />
        </div>
      )}
      {selected ? (
        <div className="stack" style={{ gap: 10 }}>
          <div>
            <div style={{ fontWeight: 600 }}>{selected.paper_title}</div>
            <div className="small muted">
              {selected.paper_id} · page {selected.page}{selected.section ? ` · ${selected.section}` : ""}
            </div>
          </div>
          {selected.quote && (
            <div className="small"><b>Supporting quote</b>
              <div className="quote-box" style={{ marginTop: 6 }}>“{selected.quote}”</div>
            </div>
          )}
          <div className="small"><b>Passage</b>
            <div className="quote-box" style={{ marginTop: 6 }}><Highlight text={selected.excerpt} quote={selected.quote} /></div>
          </div>
          <button className="btn ghost" onClick={() => setShowPage((v) => !v)}>
            <FileText size={16} /> {showPage ? "Hide page" : `View page ${selected.page}`}
          </button>
          {showPage && <img className="figure-img" src={pageUrl(selected.paper_id, selected.page)} alt={`Page ${selected.page}`} />}
        </div>
      ) : (
        <p className="small muted">Select a citation number to see its exact passage and quote.</p>
      )}

      {resp.evidence.length > 0 && (
        <div className="stack" style={{ gap: 8 }}>
          <div className="section-title" style={{ margin: "8px 0 0" }}>Retrieved passages ({resp.evidence.length})</div>
          {resp.evidence.map((e) => (
            <div
              key={e.evidence_id}
              className="ev-item"
              onClick={() => onSelect({
                evidence_id: e.evidence_id, chunk_id: e.chunk_id, paper_id: e.paper_id, paper_title: e.paper_title,
                page: e.page, section: e.section, figure_id: e.figure_id, quote: "", excerpt: e.text.slice(0, 700),
              })}
            >
              <div className="row" style={{ justifyContent: "space-between" }}>
                <b>{e.evidence_id} · {e.paper_id} p.{e.page}</b>
                <span className="row" style={{ gap: 6 }}>
                  {e.type !== "text" && <span className="badge b-interp">{e.type}</span>}
                  {e.suspicious && <span className="badge b-bad"><Flag size={11} /> flagged</span>}
                </span>
              </div>
              <div className="muted" style={{ marginTop: 4 }}>{e.text.slice(0, 160)}…</div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
