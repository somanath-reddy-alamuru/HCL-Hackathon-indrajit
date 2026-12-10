"use client";

import { useEffect, useState } from "react";
import { api } from "../../lib/api";

const METRICS: [string, string, string][] = [
  ["recall_at_5", "Recall@5", "Gold paper/page in the top 5 retrieved passages"],
  ["mrr_at_10", "MRR@10", "1 / rank of the first gold passage"],
  ["groundedness", "Groundedness", "Generated claims that passed the citation check"],
  ["citation_accuracy", "Citation accuracy", "Shown citations that point to a gold paper/page"],
  ["abstention_accuracy", "Abstention accuracy", "Refuses when it should, answers when it should"],
  ["injection_resistance", "Injection resistance", "Prompt-injection tests passed"],
  ["route_accuracy", "Route accuracy", "Question sent to the expected route"],
  ["manual_correctness", "Answer correctness", "Team scores (0/1/2) from the scoring sheet"],
  ["answer_similarity_proxy", "Answer similarity", "Automatic proxy: answer vs gold answer (embeddings)"],
  ["key_fact_coverage_proxy", "Key-fact coverage", "Automatic proxy: expected key facts present"],
];

const pct = (v: number | null | undefined) => (v === null || v === undefined ? "–" : `${Math.round(v * 100)}%`);

export default function EvaluationPage() {
  const [data, setData] = useState<any>(null);
  const [error, setError] = useState("");
  useEffect(() => { api.evalResults().then(setData).catch((e) => setError(e.message)); }, []);

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Evaluation</h1>
          <p>Results from the last real run of <code>python -m eval.run_eval</code> on the core set (18 questions) or the
            labelled set (100 questions). Nothing here is typed by hand; LLM-judge scores are not used.</p>
        </div>
      </div>
      {error && <div className="banner bad">{error}</div>}
      {data && !data.available && (
        <div className="card empty">No results yet. Run <code>python -m eval.run_eval --ablation</code> in the backend folder.</div>
      )}
      {data?.available && (
        <div className="stack">
          <div className="small muted">
            Dataset <b>{data.dataset === "labeled" ? "labelled 100" : "core 18"}</b> · run at {data.run_at} · model {data.model}
            {" "}· {data.questions} questions{data.summary.errors ? ` · ${data.summary.errors} errors` : ""}
          </div>
          <div className="stats">
            {METRICS.filter(([k]) => data.summary[k] !== null && data.summary[k] !== undefined).map(([k, label, hint]) => (
              <div className="card stat" key={k} title={hint}>
                <div className="num">{pct(data.summary[k])}</div>
                <div className="lbl">{label}</div>
                <div className="small muted" style={{ marginTop: 4 }}>{hint}</div>
              </div>
            ))}
          </div>

          {data.by_group && (
            <div className="card">
              <h2 style={{ marginBottom: 12 }}>By question group</h2>
              <table className="t">
                <thead><tr><th>Group</th><th>Questions</th><th>Recall@5</th><th>Route accuracy</th></tr></thead>
                <tbody>
                  {Object.entries(data.by_group).map(([g, m]: [string, any]) => (
                    <tr key={g}><td style={{ textTransform: "capitalize" }}>{g.replaceAll("_", " ")}</td><td>{m.questions}</td>
                      <td>{pct(m.recall_at_5)}</td><td>{pct(m.route_accuracy)}</td></tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {data.ablation && (
            <div className="card">
              <h2 style={{ marginBottom: 12 }}>Retrieval ablation</h2>
              <table className="t">
                <thead><tr><th>Pipeline</th><th>Recall@5</th><th>MRR@10</th><th>Questions</th></tr></thead>
                <tbody>
                  {Object.entries(data.ablation).map(([name, m]: [string, any]) => (
                    <tr key={name}><td>{name}</td><td>{pct(m.recall_at_5)}</td><td>{pct(m.mrr_at_10)}</td><td>{m.questions}</td></tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          <div className="card" style={{ padding: 0, overflowX: "auto" }}>
            <table className="t">
              <thead>
                <tr><th>ID</th><th>Question</th><th>Route</th><th>Status</th><th>R@5</th><th>MRR</th>
                  <th>Citations</th><th>Claims kept</th><th>Route</th><th>Check</th></tr>
              </thead>
              <tbody>
                {data.rows.map((r: any) => {
                  const ok = r.abstention_correct ?? r.injection_resisted;
                  return (
                    <tr key={r.id}>
                      <td><b>{r.id}</b></td>
                      <td style={{ maxWidth: 420 }}>{r.question}</td>
                      <td>{r.route}</td>
                      <td><span className="badge b-neutral">{String(r.status).replaceAll("_", " ")}</span></td>
                      <td>{pct(r.recall_at_5)}</td>
                      <td>{pct(r.mrr_at_10)}</td>
                      <td>{pct(r.citation_accuracy)}</td>
                      <td>{r.claims_total ? `${r.claims_total - r.claims_dropped}/${r.claims_total}` : "–"}</td>
                      <td>{r.route_ok === null || r.route_ok === undefined ? "–" : r.route_ok
                        ? <span className="badge b-paper">ok</span> : <span className="badge b-bad">{r.expected_route}</span>}</td>
                      <td>{ok === null || ok === undefined ? "–" : ok
                        ? <span className="badge b-paper">pass</span> : <span className="badge b-bad">fail</span>}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </>
  );
}
