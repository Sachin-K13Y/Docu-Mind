"use client";

import { useState, useEffect } from "react";
import {
  Trash2, FileText, Brain, BarChart3, Zap, ChevronRight,
  Search, Layers, RefreshCw, Code2, Globe, BookOpen,
} from "lucide-react";
import Link from "next/link";
import FileUpload from "@/components/FileUpload";
import ChatBox from "@/components/ChatBox";
import { Document, fetchDocuments, deleteDocument } from "@/lib/api";

// ── File type metadata ────────────────────────────────────────────────────────
const FILE_META: Record<string, { color: string; icon: React.ElementType; label: string }> = {
  pdf:      { color: "text-red-400",    icon: FileText, label: "PDF" },
  docx:     { color: "text-blue-400",   icon: FileText, label: "DOCX" },
  html:     { color: "text-orange-400", icon: Globe,    label: "HTML" },
  py:       { color: "text-yellow-400", icon: Code2,    label: "Python" },
  js:       { color: "text-amber-300",  icon: Code2,    label: "JS" },
  ts:       { color: "text-blue-300",   icon: Code2,    label: "TS" },
  java:     { color: "text-orange-300", icon: Code2,    label: "Java" },
  md:       { color: "text-purple-400", icon: BookOpen, label: "Markdown" },
  txt:      { color: "text-slate-400",  icon: FileText, label: "Text" },
};
function getFileMeta(filename: string) {
  const ext = filename.split(".").pop()?.toLowerCase() ?? "txt";
  return FILE_META[ext] ?? { color: "text-slate-400", icon: FileText, label: ext.toUpperCase() };
}

// ── Retrieval Mode Selector ───────────────────────────────────────────────────
function ModeGrid<T extends string>({
  options, value, onChange,
}: {
  options: { value: T; label: string; hint: string }[];
  value: T;
  onChange: (v: T) => void;
}) {
  return (
    <div className="flex flex-wrap gap-1.5">
      {options.map((opt) => (
        <button
          key={opt.value}
          onClick={() => onChange(opt.value)}
          title={opt.hint}
          className={`mode-option ${value === opt.value ? "active" : ""}`}
        >
          {opt.label}
        </button>
      ))}
    </div>
  );
}

// ── Toggle ────────────────────────────────────────────────────────────────────
function Toggle({ enabled, onChange, label, hint }: {
  enabled: boolean; onChange: (v: boolean) => void; label: string; hint: string;
}) {
  return (
    <div className="flex items-center justify-between gap-3">
      <div>
        <p className="text-xs font-medium text-text-primary">{label}</p>
        <p className="text-[10px] text-text-muted mt-0.5">{hint}</p>
      </div>
      <button
        onClick={() => onChange(!enabled)}
        className={`toggle-track ${enabled ? "active" : ""}`}
        aria-label={`Toggle ${label}`}
      >
        <div className="toggle-thumb" />
      </button>
    </div>
  );
}

// ── Section heading ──────────────────────────────────────────────────────────
function SectionLabel({ children }: { children: React.ReactNode }) {
  return (
    <p className="text-[10px] font-bold uppercase tracking-widest text-text-muted mb-2 px-1">
      {children}
    </p>
  );
}

// ── Divider ───────────────────────────────────────────────────────────────────
function Divider() {
  return <div className="h-px bg-white/[0.05] my-3" />;
}

// ── Main Page ─────────────────────────────────────────────────────────────────
export default function Home() {
  const [documents, setDocuments] = useState<Document[]>([]);
  const [activeDoc, setActiveDoc] = useState<Document | null>(null);
  const [loadingDocs, setLoadingDocs] = useState(true);

  // Retrieval settings
  const [retrievalMode, setRetrievalMode] = useState<"dense" | "hybrid">("dense");
  const [queryMode, setQueryMode] = useState<"raw" | "hyde" | "step_back" | "multi_query">("raw");
  const [rerank, setRerank] = useState(false);

  useEffect(() => {
    fetchDocuments()
      .then(setDocuments)
      .catch(console.error)
      .finally(() => setLoadingDocs(false));
  }, []);

  const handleUploaded = (doc: Document) => {
    setDocuments((prev) => [doc, ...prev]);
    setActiveDoc(doc);
  };

  const handleDelete = async (docId: string, e: React.MouseEvent) => {
    e.stopPropagation();
    try {
      await deleteDocument(docId);
      setDocuments((prev) => prev.filter((d) => d.id !== docId));
      if (activeDoc?.id === docId) setActiveDoc(null);
    } catch { alert("Failed to delete document"); }
  };

  const advancedCount = [retrievalMode === "hybrid", queryMode !== "raw", rerank].filter(Boolean).length;

  return (
    <>
      {/* ── Animated background ── */}
      <div className="bg-animated" aria-hidden />

      {/* ── App shell ── */}
      <div className="relative z-10 flex flex-col h-screen overflow-hidden">

        {/* ── Top bar ── */}
        <header className="flex items-center justify-between px-5 py-3 border-b border-white/[0.06]
          bg-white/[0.01] backdrop-blur-md flex-shrink-0">
          <div className="flex items-center gap-3">
            {/* Logo */}
            <div className="relative">
              <div className="absolute inset-0 rounded-xl bg-violet/40 blur-md" />
              <div className="relative w-8 h-8 rounded-xl flex items-center justify-center bg-gradient-violet">
                <Brain size={16} className="text-white" />
              </div>
            </div>
            <div>
              <span className="text-base font-bold font-display gradient-text">DocuMind</span>
              <span className="ml-2 text-[10px] text-text-muted font-mono">v2.0</span>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <span className="hidden sm:block text-xs text-text-muted">
              Llama 3 · MiniLM · ChromaDB
            </span>
            <Link href="/eval" className="btn-ghost">
              <BarChart3 size={12} />
              Eval Dashboard
            </Link>
          </div>
        </header>

        {/* ── Body ── */}
        <div className="flex flex-1 overflow-hidden">

          {/* ── Sidebar ── */}
          <aside className="w-[280px] flex-shrink-0 border-r border-white/[0.05]
            bg-white/[0.01] overflow-y-auto flex flex-col">
            <div className="p-4 space-y-4 flex-1">

              {/* Upload */}
              <div>
                <SectionLabel>Upload</SectionLabel>
                <FileUpload onDocumentUploaded={handleUploaded} />
              </div>

              <Divider />

              {/* Document list */}
              <div>
                <SectionLabel>
                  Library
                  {documents.length > 0 && (
                    <span className="ml-1.5 text-text-muted normal-case font-normal">
                      · {documents.length}
                    </span>
                  )}
                </SectionLabel>

                {loadingDocs ? (
                  <div className="space-y-2">
                    {[1,2].map(i => (
                      <div key={i} className="h-10 rounded-xl shimmer" />
                    ))}
                  </div>
                ) : documents.length === 0 ? (
                  <p className="text-xs text-text-muted text-center py-4">
                    No documents yet
                  </p>
                ) : (
                  <div className="space-y-1">
                    {documents.map((doc) => {
                      const meta = getFileMeta(doc.filename);
                      const Icon = meta.icon;
                      const isActive = activeDoc?.id === doc.id;
                      return (
                        <div
                          key={doc.id}
                          onClick={() => setActiveDoc(doc)}
                          className={`doc-item group ${isActive ? "active" : ""}`}
                        >
                          <div className={`w-6 h-6 rounded-lg flex items-center justify-center flex-shrink-0
                            ${isActive ? "bg-violet/20" : "bg-white/5"}`}>
                            <Icon size={12} className={isActive ? "text-violet-light" : meta.color} />
                          </div>
                          <div className="flex-1 min-w-0">
                            <p className={`text-xs font-medium truncate ${isActive ? "text-text-primary" : "text-text-secondary"}`}>
                              {doc.filename}
                            </p>
                            <p className="text-[10px] text-text-muted">{meta.label}</p>
                          </div>
                          <button
                            onClick={(e) => handleDelete(doc.id, e)}
                            className="opacity-0 group-hover:opacity-100 transition-opacity p-1
                              hover:text-red-400 text-text-muted rounded-md hover:bg-red-400/10"
                          >
                            <Trash2 size={11} />
                          </button>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              <Divider />

              {/* Advanced retrieval settings */}
              <div>
                <SectionLabel>
                  Retrieval Settings
                  {advancedCount > 0 && (
                    <span className="ml-1.5 normal-case font-normal">
                      <span className="inline-flex items-center justify-center w-4 h-4
                        rounded-full bg-violet/30 text-violet-light text-[9px] font-bold">
                        {advancedCount}
                      </span>
                    </span>
                  )}
                </SectionLabel>

                <div className="space-y-3">
                  {/* Retrieval mode */}
                  <div>
                    <p className="text-[10px] text-text-muted mb-1.5 flex items-center gap-1.5">
                      <Search size={10} />
                      Retrieval Mode
                    </p>
                    <ModeGrid
                      value={retrievalMode}
                      onChange={setRetrievalMode}
                      options={[
                        { value: "dense",  label: "Dense",  hint: "Cosine similarity (semantic)" },
                        { value: "hybrid", label: "Hybrid BM25 + RRF", hint: "+5-15% NDCG@10 on BEIR" },
                      ]}
                    />
                  </div>

                  {/* Query mode */}
                  <div>
                    <p className="text-[10px] text-text-muted mb-1.5 flex items-center gap-1.5">
                      <Layers size={10} />
                      Query Transformation
                    </p>
                    <ModeGrid
                      value={queryMode}
                      onChange={setQueryMode}
                      options={[
                        { value: "raw",         label: "Raw",        hint: "No transformation" },
                        { value: "hyde",         label: "HyDE",       hint: "Hypothetical document" },
                        { value: "step_back",    label: "Step-Back",  hint: "Broader query" },
                        { value: "multi_query",  label: "Multi-Q",    hint: "N paraphrases" },
                      ]}
                    />
                  </div>

                  {/* Re-ranking toggle */}
                  <Toggle
                    label="Cross-Encoder Re-ranking"
                    hint="ms-marco-MiniLM · +6-9% MRR@10"
                    enabled={rerank}
                    onChange={setRerank}
                  />
                </div>
              </div>

              <Divider />

              {/* How it works */}
              <div>
                <SectionLabel>How it works</SectionLabel>
                <ol className="space-y-2.5">
                  {[
                    ["Upload", "PDF, DOCX, HTML, code, or text"],
                    ["Retrieve", "Hybrid BM25 + semantic search"],
                    ["Re-rank", "Cross-encoder precision scoring"],
                    ["Generate", "Llama 3 grounded answer"],
                  ].map(([step, desc], i) => (
                    <li key={step} className="flex items-start gap-2.5">
                      <span className="w-5 h-5 rounded-full flex items-center justify-center flex-shrink-0 mt-0.5
                        bg-violet/10 text-violet-light text-[10px] font-bold">
                        {i + 1}
                      </span>
                      <div>
                        <p className="text-xs font-semibold text-text-secondary">{step}</p>
                        <p className="text-[10px] text-text-muted">{desc}</p>
                      </div>
                    </li>
                  ))}
                </ol>
              </div>

            </div>

            {/* Sidebar footer */}
            <div className="p-4 border-t border-white/[0.05]">
              <Link href="/eval"
                className="flex items-center gap-2 w-full px-3 py-2.5 rounded-xl
                  bg-white/[0.03] border border-white/[0.07]
                  hover:bg-violet/10 hover:border-violet/30 transition-all group">
                <BarChart3 size={13} className="text-text-muted group-hover:text-violet-light transition-colors" />
                <span className="text-xs text-text-secondary group-hover:text-text-primary transition-colors">
                  RAGAS Evaluation
                </span>
                <ChevronRight size={12} className="ml-auto text-text-muted group-hover:text-violet-light transition-colors" />
              </Link>
            </div>
          </aside>

          {/* ── Chat area ── */}
          <main className="flex-1 flex flex-col overflow-hidden">
            <ChatBox
              activeDocumentId={activeDoc?.id}
              activeDocumentName={activeDoc?.filename}
              retrievalMode={retrievalMode}
              queryMode={queryMode}
              rerank={rerank}
            />
          </main>
        </div>
      </div>
    </>
  );
}
