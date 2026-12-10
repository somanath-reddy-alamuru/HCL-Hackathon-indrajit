"use client";

import { AlertTriangle, CheckCircle2, HelpCircle, Info, ShieldAlert } from "lucide-react";
import type { AskResponse, Citation, Claim } from "../lib/types";

const ROUTE_LABEL: Record<string, string> = {
  lookup: "Lookup", compare: "Compare", visual: "Visual", synthesis: "Synthesis",
  clarify: "Clarify", not_in_collection: "Not in collection",
};

export function KindBadge({ kind }: { kind: Claim["kind"] }) {
  if (kind === "ai_interpretation") return <span className="badge b-interp">AI interpretation</span>;
  if (kind === "ai_suggestion") return <span className="badge b-suggest">AI-generated suggestion</span>;
  return <span className="badge b-paper">From paper</span>;
}

const num = (c: Citation) => c.evidence_id.replace(/^E/, "");

function ClaimRow({ claim, active, onCite }: { claim: Claim; active?: string; onCite: (c: Citation) => void }) {
  return (
    <div className="claim">
      <div className="claim-text">
        {claim.text}
        {claim.citations.map((c) => (
          <button
            key={c.evidence_id + c.chunk_id}
            className={`cite ${active === c.chunk_id ? "active" : ""}`}
            title={`${c.paper_title} · page ${c.page}`}
            onClick={() => onCite(c)}
          >
            {num(c)}
          </button>
        ))}
      </div>
      <KindBadge kind={claim.kind} />
    </div>
  );
}

export default function AnswerView({
  resp, active, onCite, onOption,
}: {
  resp: AskResponse;
  active?: string;
  onCite: (c: Citation) => void;
  onOption?: (o: string) => void;
}) {
  const statusBadge =
    resp.status === "answered" ? <span className="badge b-paper"><CheckCircle2 size={13} /> Verified answer</span>
      : resp.status === "insufficient_evidence" ? <span className="badge b-warn">Not enough evidence</span>
      : resp.status === "needs_clarification" ? <span className="badge b-neutral">Needs clarification</span>
      : resp.status === "not_in_collection" ? <span className="badge b-neutral">Not in collection</span>
      : <span className="badge b-bad">Generation unavailable</span>;

  const verified = resp.checks.claims_total - resp.checks.claims_dropped;

  return (
    <div className="card stack">
      <div className="answer-head">
        <h2 style={{ fontSize: 18 }}>{resp.question}</h2>
        <div className="row">
          <span className="badge b-neutral">{ROUTE_LABEL[resp.route] || resp.route}</span>
          {statusBadge}
        </div>
      </div>

      {resp.status === "insufficient_evidence" && (
        <div className="banner warn"><AlertTriangle size={18} />
          <div><b>The papers do not contain enough evidence to answer this.</b><br />{resp.missing_info}</div>
        </div>
      )}
      {(resp.status === "needs_clarification" || resp.status === "not_in_collection") && (
        <div className="banner info"><HelpCircle size={18} /><div>{resp.missing_info}</div></div>
      )}
      {resp.status === "generation_unavailable" && (
        <div className="banner bad"><ShieldAlert size={18} />
          <div>The language model is unavailable right now. The retrieved evidence is shown on the right.</div>
        </div>
      )}
      {resp.options.length > 0 && (
        <div className="row">
          {resp.options.map((o) => (
            <button key={o} className="chip" onClick={() => onOption?.(o)}>{o}</button>
          ))}
        </div>
      )}
      {resp.warnings.map((w) => (
        <div key={w} className="banner warn small"><Info size={16} /><div>{w}</div></div>
      ))}

      {resp.table && (
        <div style={{ overflowX: "auto" }}>
          <table className="t cmp">
            <thead>
              <tr>
                <th>Dimension</th>
                {resp.table.papers.map((p) => <th key={p.paper_id} title={p.title}>{p.short || p.title.split(":")[0]}</th>)}
              </tr>
            </thead>
            <tbody>
              {resp.table.rows.map((row) => (
                <tr key={row.aspect}>
                  <td>{row.aspect}</td>
                  {resp.table!.papers.map((p) => {
                    const cell = row.cells.find((c) => c.paper_id === p.paper_id);
                    const claim = cell?.claim;
                    if (!claim || claim.note) {
                      return <td key={p.paper_id} className="not-reported">{claim?.text || "Not reported"}</td>;
                    }
                    return (
                      <td key={p.paper_id}>
                        {claim.text}
                        {claim.citations.map((c) => (
                          <button key={c.chunk_id} className={`cite ${active === c.chunk_id ? "active" : ""}`}
                            onClick={() => onCite(c)}>{num(c)}</button>
                        ))}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {resp.sections.map((s) => (
        <div key={s.title}>
          <div className="section-title">{s.title}</div>
          {s.claims.map((c, i) => <ClaimRow key={i} claim={c} active={active} onCite={onCite} />)}
        </div>
      ))}

      <div className="checks">
        {resp.checks.claims_total > 0 && <span>{verified} of {resp.checks.claims_total} claims verified</span>}
        {resp.checks.best_score > 0 && <span>best match {resp.checks.best_score.toFixed(2)}</span>}
        {resp.checks.expanded && <span>query expanded</span>}
        {resp.checks.reranked && <span>reranked</span>}
        {resp.checks.regenerated && <span>regenerated once</span>}
        <span>{(resp.latency_ms / 1000).toFixed(1)} s</span>
      </div>
    </div>
  );
}
