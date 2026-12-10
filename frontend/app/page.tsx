"use client";

import { Fragment, useCallback, useEffect, useRef, useState } from "react";
import { ChevronDown, ChevronRight, Loader2, UploadCloud } from "lucide-react";
import { api, figureUrl } from "../lib/api";
import type { Figure, Paper } from "../lib/types";
import { libraryStore, useStore } from "../lib/store";

function StatusPill({ p }: { p: Paper }) {
  const cls = p.status === "indexed" ? "b-paper" : p.status === "failed" ? "b-bad"
    : p.status === "processing" ? "b-interp" : "b-neutral";
  return (
    <span className={`badge status-pill ${cls}`} title={p.error || ""}>
      {p.status === "processing" && <Loader2 size={12} className="spin" />}{p.status}
    </span>
  );
}

function PaperDetail({ p }: { p: Paper }) {
  const [figs, setFigs] = useState<Figure[] | null>(null);
  const [card, setCard] = useState<Record<string, any>>({});
  useEffect(() => {
    api.figures(p.paper_id).then(setFigs).catch(() => setFigs([]));
    api.card(p.paper_id).then(setCard).catch(() => setCard({}));
  }, [p.paper_id]);
  const field = (k: string) => card?.[k]?.text || (card?.[k]?.items || []).join(", ");
  return (
    <div className="stack" style={{ padding: "8px 4px 12px" }}>
      {card && Object.keys(card).length > 0 && (
        <div className="small" style={{ display: "grid", gridTemplateColumns: "140px 1fr", gap: "6px 12px" }}>
          {["objective", "method", "datasets", "limitations"].map((k) => field(k) && (
            <Fragment key={k}>
              <b style={{ textTransform: "capitalize" }}>{k}</b>
              <span className="muted">{field(k)}</span>
            </Fragment>
          ))}
        </div>
      )}
      <div className="small muted">{p.authors} · {p.source_site} · {p.identifier} · Licence: {p.licence || "not recorded"}</div>
      {figs === null ? <div className="muted small">Loading figures…</div> : figs.length === 0 ? (
        <div className="muted small">No figures or tables were extracted.</div>
      ) : (
        <div className="fig-grid">
          {figs.map((f) => (
            <div className="fig-card" key={f.figure_id}>
              <img src={figureUrl(f.figure_id)} alt={f.caption} loading="lazy" />
              <div className="cap">
                <div className="row" style={{ justifyContent: "space-between" }}>
                  <b>{f.kind === "table" ? "Table" : "Figure"} {f.number} · p.{f.page}</b>
                  {f.crop_mode !== "crop" && <span className="badge b-warn">{f.crop_mode.replace("_", " ")}</span>}
                  {!f.legible && <span className="badge b-bad">unreadable</span>}
                </div>
                <div className="muted" style={{ marginTop: 4 }}>{f.caption.slice(0, 140)}</div>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export default function LibraryPage() {
  const [papers, setPapers] = useState<Paper[]>([]);
  const [open, setOpen] = useState<string | null>(null);
  const [over, setOver] = useState(false);
  // Upload status is kept in a module-level store so it survives switching tabs mid-upload.
  const { busy, msg } = useStore(libraryStore);
  const setBusy = (busy: boolean) => libraryStore.set({ busy });
  const setMsg = (msg: { kind: "ok" | "bad"; text: string } | null) => libraryStore.set({ msg });
  const input = useRef<HTMLInputElement>(null);

  const load = useCallback(() => api.papers().then(setPapers).catch((e) => setMsg({ kind: "bad", text: e.message })), []);
  useEffect(() => { load(); }, [load]);
  useEffect(() => {
    if (!papers.some((p) => p.status === "processing")) return;
    const t = setInterval(load, 4000);
    return () => clearInterval(t);
  }, [papers, load]);

  async function upload(files: File[]) {
    const pdfs = files.filter((f) => f.name.toLowerCase().endsWith(".pdf"));
    if (!pdfs.length) return setMsg({ kind: "bad", text: "Please choose PDF files." });
    if (libraryStore.get().busy) return;
    setBusy(true);
    setMsg(null);
    try {
      const r = await api.upload(pdfs);
      setMsg({ kind: "ok", text: `Processing ${r.jobs.length} paper(s). Figures, cards and embeddings are being built.` });
      setTimeout(load, 800);
    } catch (e: any) {
      setMsg({ kind: "bad", text: e.message });
    } finally {
      setBusy(false);
    }
  }

  const indexed = papers.filter((p) => p.status === "indexed");
  const totals = {
    papers: indexed.length,
    pages: indexed.reduce((a, p) => a + p.num_pages, 0),
    chunks: indexed.reduce((a, p) => a + p.chunks, 0),
    figures: indexed.reduce((a, p) => a + p.figures, 0),
  };

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Paper library</h1>
          <p>Ten open-access Advanced RAG papers across graph-based, agentic and multimodal RAG. Each PDF is parsed page by
            page, its figures and tables are cropped and described, and every chunk keeps its paper, section and page.</p>
        </div>
      </div>

      <div className="stats">
        {[["Papers indexed", totals.papers], ["Pages", totals.pages], ["Text chunks", totals.chunks],
          ["Figures & tables", totals.figures]].map(([l, n]) => (
          <div className="card stat" key={l as string}><div className="num">{n}</div><div className="lbl">{l}</div></div>
        ))}
      </div>

      <div className={`drop ${over ? "over" : ""}`} style={{ marginBottom: 20 }}
        onClick={() => input.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); upload(Array.from(e.dataTransfer.files)); }}>
        {busy ? <Loader2 className="spin" /> : <UploadCloud size={28} color="#2b7a78" />}
        <div style={{ fontWeight: 600, marginTop: 8 }}>Drop research-paper PDFs here, or click to choose</div>
        <div className="small muted">PDF only · up to 30 MB and 80 pages each · up to 10 files at once</div>
        <input ref={input} type="file" accept="application/pdf" multiple hidden
          onChange={(e) => { upload(Array.from(e.target.files || [])); e.target.value = ""; }} />
      </div>
      {msg && <div className={`banner ${msg.kind === "ok" ? "info" : "bad"}`} style={{ marginBottom: 16 }}>{msg.text}</div>}

      <div className="card" style={{ padding: 0 }}>
        <table className="t">
          <thead>
            <tr><th style={{ width: 36 }} /><th>ID</th><th>Title</th><th>Year</th><th>Source</th><th>Status</th>
              <th>Pages</th><th>Chunks</th><th>Figures</th></tr>
          </thead>
          <tbody>
            {papers.map((p) => (
              <Fragment key={p.paper_id}>
                <tr style={{ cursor: p.status === "indexed" ? "pointer" : "default" }}
                  onClick={() => p.status === "indexed" && setOpen(open === p.paper_id ? null : p.paper_id)}>
                  <td>{p.status === "indexed" && (open === p.paper_id ? <ChevronDown size={16} /> : <ChevronRight size={16} />)}</td>
                  <td><b>{p.paper_id}</b></td>
                  <td>{p.title}</td>
                  <td>{p.year}</td>
                  <td className="small muted">{p.source_site}</td>
                  <td><StatusPill p={p} /></td>
                  <td>{p.num_pages || "–"}</td>
                  <td>{p.chunks || "–"}</td>
                  <td>{p.figures || "–"}</td>
                </tr>
                {open === p.paper_id && (
                  <tr><td /><td colSpan={8}><PaperDetail p={p} /></td></tr>
                )}
              </Fragment>
            ))}
            {!papers.length && <tr><td colSpan={9} className="empty">No papers yet. Upload PDFs or run the build script.</td></tr>}
          </tbody>
        </table>
      </div>
    </>
  );
}
