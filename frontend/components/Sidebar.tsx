"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { BarChart3, Columns2, Library, MessageSquareText, Sparkles } from "lucide-react";
import { api } from "../lib/api";
import type { Health } from "../lib/types";

const links = [
  { href: "/", label: "Library", icon: Library },
  { href: "/ask", label: "Ask", icon: MessageSquareText },
  { href: "/compare", label: "Compare", icon: Columns2 },
  { href: "/synthesis", label: "Synthesis", icon: Sparkles },
  { href: "/evaluation", label: "Evaluation", icon: BarChart3 },
];

export default function Sidebar() {
  const path = usePathname();
  const [health, setHealth] = useState<Health | null>(null);
  const [down, setDown] = useState(false);

  useEffect(() => {
    const load = () =>
      api.health().then((h) => { setHealth(h); setDown(false); }).catch(() => setDown(true));
    load();
    const t = setInterval(load, 20000);
    return () => clearInterval(t);
  }, []);

  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="brand-mark">IQ</div>
        <div>
          <div className="brand-name">ResearchIQ</div>
          <div className="brand-sub">Multimodal Advanced RAG</div>
        </div>
      </div>
      <nav className="nav">
        {links.map(({ href, label, icon: Icon }) => (
          <Link key={href} href={href} className={path === href ? "active" : ""}>
            <Icon size={18} /> {label}
          </Link>
        ))}
      </nav>
      <div className="health">
        {down ? (
          <><span className="dot" style={{ background: "#f5a524" }} />Server waking up…</>
        ) : health ? (
          <>
            <div><span className="dot" style={{ background: "#5ec2b7" }} />API online</div>
            <div style={{ marginTop: 6 }}>{health.papers_indexed} of {health.papers_total} papers indexed</div>
            <div>{health.llm_configured ? `Model: ${health.model}` : "Gemini key missing"}</div>
          </>
        ) : (
          "Connecting…"
        )}
      </div>
    </aside>
  );
}
