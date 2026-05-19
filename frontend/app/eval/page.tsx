"use client";

import { useState, useEffect, useCallback } from "react";
import {
  Brain, BarChart3, RefreshCw, TrendingUp, Shield,
  Target, Search, Home, ChevronLeft, Zap, Activity,
} from "lucide-react";
import Link from "next/link";
import { fetchEvalHistory, EvalResult } from "@/lib/api";

// ── Score helpers ──────────────────────────────────────────────────────────────
function scoreColor(s: number) {
  if (s >= 0.8) return "text-emerald-400";
  if (s >= 0.6) return "text-amber-400";
  return "text-red-400";
}
function scoreBg(s: number) {
  if (s >= 0.8) return "bg-emerald-500";
  if (s >= 0.6) return "bg-amber-500";
  return "bg-red-500";
}
function scoreGlow(s: number) {
  if (s >= 0.8) return "shadow-[0_0_12px_rgba(16,185,129,0.3)]";
  if (s >= 0.6) return "shadow-[0_0_12px_rgba(245,158,11,0.3)]";
  return "shadow-[0_0_12px_rgba(239,68,68,0.3)]";
}

// ── Animated ring ─────────────────────────────────────────────────────────────
function ScoreRing({ score, size = 80 }: { score: number; size?: number }) {
  const r = (size - 10) / 2;
  const circ = 2 * Math.PI * r;
  const dash = (score * circ).toFixed(1);
  const color = score >= 0.8 ? "#10b981" : score >= 0.6 ? "#f59e0b" : "#ef4444";

  return (
    <svg width={size} height={size} className="rotate-[-90deg]">
      <circle cx={size/2} cy={size/2} r={r} fill="none" stroke="rgba(255,255,255,0.05)" strokeWidth={6} />
      <circle
        cx={size/2} cy={size/2} r={r} fill="none"
        stroke={color} strokeWidth={6} strokeLinecap="round"
        strokeDasharray={`${dash} ${circ}`}
        style={{ transition: "stroke-dasharray 1s cubic-bezier(0.16,1,0.3,1)" }}
      />
    </svg>
  );
}

// ── Metric bar card ───────────────────────────────────────────────────────────
function MetricCard({ label, value, icon: Icon, description }: {
  label: string; value: number | null; icon: React.ElementType; description: string;
}) {
  return (
    <div className="glass rounded-2xl p-5 flex flex-col gap-4 hover:bg-white/[0.05] transition-all duration-300
      group relative overflow-hidden">
      {/* Glow */}
      <div className="absolute inset-0 rounded-2xl opacity-0 group-hover:opacity-100 transition-opacity duration-300
        bg-gradient-to-br from-violet/5 to-transparent pointer-events-none" />

      <div className="relative flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-xl bg-violet/15 flex items-center justify-center">
            <Icon size={14} className="text-violet-light" />
          </div>
          <span className="text-sm font-semibold text-text-primary">{label}</span>
        </div>
        {value !== null && (
          <ScoreRing score={value} size={44} />
        )}
      </div>

      {value !== null ? (
        <>
          <div className={`text-3xl font-bold font-mono ${scoreColor(value)}`}>
            {(value * 100).toFixed(1)}
            <span className="text-lg text-text-muted">%</span>
          </div>
          <div className="score-bar rounded-full">
            <div
              className={`score-bar-fill rounded-full transition-all duration-1000 ${scoreBg(value)}`}
              style={{ width: `${value * 100}%` }}
            />
          </div>
        </>
      ) : (
        <div className="text-2xl font-mono text-text-muted">N/A</div>
      )}

      <p className="text-[11px] text-text-muted leading-relaxed">{description}</p>
    </div>
  );
}

// ── Sparkline SVG ─────────────────────────────────────────────────────────────
function Sparkline({ values }: { values: number[] }) {
  if (values.length < 2) return (
    <p className="text-xs text-text-muted">Need 2+ evaluations to show trend.</p>
  );

  const W = 280, H = 60, pad = 6;
  const min = Math.min(...values), max = Math.max(...values);
  const range = max - min || 0.01;
  const pts = values.map((v, i) => {
    const x = pad + (i / (values.length - 1)) * (W - 2*pad);
    const y = H - pad - ((v - min) / range) * (H - 2*pad);
    return [x, y] as [number, number];
  });
  const poly = pts.map(([x,y]) => `${x},${y}`).join(" ");
  const last = values[values.length - 1];
  const prev = values[values.length - 2];
  const up = last >= prev;
  const color = up ? "#10b981" : "#ef4444";

  return (
    <div className="space-y-2">
      <svg width={W} height={H}>
        {/* Gradient fill */}
        <defs>
          <linearGradient id="sparkGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={color} stopOpacity="0.2" />
            <stop offset="100%" stopColor={color} stopOpacity="0" />
          </linearGradient>
        </defs>
        <polygon
          points={`${pts[0][0]},${H} ${poly} ${pts[pts.length-1][0]},${H}`}
          fill="url(#sparkGrad)"
        />
        <polyline points={poly} fill="none" stroke={color} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
        {pts.map(([x,y], i) => (
          <circle key={i} cx={x} cy={y} r={3} fill={color} />
        ))}
      </svg>
      <div className={`flex items-center gap-1.5 text-xs font-semibold ${up ? "text-emerald-400" : "text-red-400"}`}>
        <TrendingUp size={12} style={{ transform: up ? "none" : "scaleY(-1)" }} />
        {up ? "Improving" : "Declining"} · {(last * 100).toFixed(0)}% latest
      </div>
    </div>
  );
}

// ── Eval row ──────────────────────────────────────────────────────────────────
function EvalRow({ eval: e, index }: { eval: EvalResult; index: number }) {
  const m = e.metrics;
  return (
    <div
      className="glass rounded-xl p-4 hover:bg-white/[0.04] hover:border-violet/20
        transition-all duration-200 animate-fade-up"
      style={{ animationDelay: `${index * 40}ms` }}
    >
      <div className="flex items-start gap-3 mb-3">
        {/* Score ring */}
        <div className={`relative flex-shrink-0 ${scoreGlow(m.composite_score)} rounded-full`}>
          <ScoreRing score={m.composite_score} size={48} />
          <span className={`absolute inset-0 flex items-center justify-center text-xs font-bold font-mono
            rotate-90 ${scoreColor(m.composite_score)}`}>
            {(m.composite_score * 100).toFixed(0)}
          </span>
        </div>

        <div className="flex-1 min-w-0">
          <p className="text-sm text-text-primary font-medium line-clamp-2 mb-2">{e.question}</p>

          {/* Mini metric bars */}
          <div className="grid grid-cols-2 gap-x-4 gap-y-1.5">
            {[
              { label: "Faithful", value: m.faithfulness },
              { label: "Relevancy", value: m.answer_relevancy },
              { label: "Precision", value: m.context_precision },
              { label: "Recall", value: m.context_recall },
            ].map(({ label, value }) => value !== null ? (
              <div key={label} className="flex items-center gap-2">
                <span className="text-[10px] text-text-muted w-14 flex-shrink-0">{label}</span>
                <div className="flex-1 score-bar rounded-full">
                  <div
                    className={`score-bar-fill rounded-full transition-all duration-700 ${scoreBg(value)}`}
                    style={{ width: `${value * 100}%` }}
                  />
                </div>
                <span className={`text-[10px] font-mono font-bold w-7 text-right ${scoreColor(value)}`}>
                  {(value * 100).toFixed(0)}
                </span>
              </div>
            ) : null)}
          </div>
        </div>
      </div>

      {/* Badges */}
      <div className="flex items-center gap-1.5 flex-wrap">
        <span className="pill pill-violet">{e.retrieval_mode}</span>
        {e.query_mode !== "raw" && <span className="pill pill-cyan">{e.query_mode}</span>}
        {e.reranked && <span className="pill pill-amber">reranked</span>}
        <span className="text-[10px] text-text-muted ml-auto">
          {new Date(e.timestamp).toLocaleString()}
        </span>
      </div>
    </div>
  );
}

// ── Main Dashboard ────────────────────────────────────────────────────────────
export default function EvalDashboard() {
  const [evals, setEvals] = useState<EvalResult[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true); setError(null);
    try {
      const data = await fetchEvalHistory();
      setEvals(data.sort((a, b) => new Date(b.timestamp).getTime() - new Date(a.timestamp).getTime()));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load");
    } finally { setLoading(false); }
  }, []);

  useEffect(() => { load(); }, [load]);

  const avg = evals.length > 0 ? {
    faithfulness:     evals.reduce((s, e) => s + e.metrics.faithfulness, 0) / evals.length,
    answer_relevancy: evals.reduce((s, e) => s + e.metrics.answer_relevancy, 0) / evals.length,
    context_precision:evals.reduce((s, e) => s + e.metrics.context_precision, 0) / evals.length,
    context_recall:   (() => {
      const filtered = evals.filter(e => e.metrics.context_recall !== null);
      return filtered.length ? filtered.reduce((s, e) => s + (e.metrics.context_recall ?? 0), 0) / filtered.length : null;
    })(),
    composite_score:  evals.reduce((s, e) => s + e.metrics.composite_score, 0) / evals.length,
  } : null;

  const compositeHistory = [...evals].reverse().map(e => e.metrics.composite_score);

  const byMode = evals.reduce((acc, e) => {
    const k = e.retrieval_mode;
    if (!acc[k]) acc[k] = [];
    acc[k].push(e.metrics.composite_score);
    return acc;
  }, {} as Record<string, number[]>);

  return (
    <>
      <div className="bg-animated" aria-hidden />

      <div className="relative z-10 min-h-screen">
        {/* Header */}
        <header className="sticky top-0 z-20 border-b border-white/[0.06] backdrop-blur-md bg-base/80">
          <div className="max-w-6xl mx-auto px-6 py-3.5 flex items-center justify-between">
            <div className="flex items-center gap-3">
              <div className="relative">
                <div className="absolute inset-0 rounded-xl bg-violet/40 blur-md" />
                <div className="relative w-8 h-8 rounded-xl flex items-center justify-center bg-gradient-violet">
                  <Brain size={15} className="text-white" />
                </div>
              </div>
              <div>
                <span className="text-sm font-bold font-display gradient-text">DocuMind</span>
                <span className="text-text-muted text-xs ml-2">/ Evaluation Dashboard</span>
              </div>
            </div>

            <div className="flex items-center gap-2">
              <button onClick={load} disabled={loading}
                className="btn-ghost disabled:opacity-40">
                <RefreshCw size={11} className={loading ? "animate-spin" : ""} />
                Refresh
              </button>
              <Link href="/" className="btn-ghost">
                <ChevronLeft size={11} />
                Chat
              </Link>
            </div>
          </div>
        </header>

        <div className="max-w-6xl mx-auto px-6 py-8 space-y-8">
          {/* Title */}
          <div>
            <h1 className="text-2xl font-bold font-display gradient-text-warm mb-1">
              RAGAS Evaluation Dashboard
            </h1>
            <p className="text-text-secondary text-sm">
              Track retrieval quality, faithfulness, and answer relevance.
              {evals.length > 0 && (
                <span className="ml-2 pill pill-violet">{evals.length} evaluations</span>
              )}
            </p>
          </div>

          {error && (
            <div className="glass rounded-xl p-4 border-red-500/30 bg-red-500/5 text-red-300 text-sm">
              {error} — Make sure the backend is running at{" "}
              <code className="text-red-200 bg-red-500/20 px-1.5 rounded">http://localhost:8000</code>
            </div>
          )}

          {loading && (
            <div className="flex items-center gap-2.5 text-text-muted text-sm">
              <RefreshCw size={14} className="animate-spin text-violet-light" />
              Loading evaluations…
            </div>
          )}

          {/* Empty state */}
          {!loading && evals.length === 0 && !error && (
            <div className="glass rounded-2xl p-16 text-center">
              <div className="relative w-16 h-16 rounded-2xl flex items-center justify-center mx-auto mb-5
                bg-violet/10 border border-violet/20">
                <Activity size={28} className="text-violet-light" />
              </div>
              <h3 className="text-text-primary font-semibold text-lg mb-2">No evaluations yet</h3>
              <p className="text-text-muted text-sm max-w-md mx-auto mb-6">
                After each chat response, call{" "}
                <code className="px-1.5 py-0.5 rounded bg-white/[0.06] text-violet-light">POST /evaluate</code>
                {" "}to track RAGAS metrics. They'll appear here.
              </p>
              <Link href="/"
                className="btn-primary inline-flex">
                <Brain size={14} />
                Start Chatting
              </Link>
            </div>
          )}

          {!loading && avg && (
            <>
              {/* Metric cards */}
              <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
                <MetricCard label="Faithfulness"   value={avg.faithfulness}      icon={Shield}   description="No hallucinations — every claim is grounded in retrieved context" />
                <MetricCard label="Relevancy"      value={avg.answer_relevancy}  icon={Target}   description="Answer directly addresses the question asked" />
                <MetricCard label="Precision"      value={avg.context_precision} icon={Search}   description="Retrieved chunks are relevant, not noise" />
                <MetricCard label="Recall"         value={avg.context_recall}    icon={BarChart3} description="Context covers all key facts (requires reference answer)" />
              </div>

              {/* Composite + trend */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
                {/* Composite */}
                <div className="glass rounded-2xl p-6">
                  <div className="flex items-center gap-2 mb-4">
                    <Zap size={14} className="text-violet-light" />
                    <h3 className="text-sm font-semibold text-text-primary">Composite Score (avg)</h3>
                  </div>
                  <div className="flex items-end gap-4">
                    <div className={`text-5xl font-bold font-mono ${scoreColor(avg.composite_score)}`}>
                      {(avg.composite_score * 100).toFixed(1)}
                      <span className="text-2xl text-text-muted">%</span>
                    </div>
                    <ScoreRing score={avg.composite_score} size={64} />
                  </div>
                  <div className="mt-4 score-bar rounded-full" style={{ height: 6 }}>
                    <div
                      className={`score-bar-fill rounded-full ${scoreBg(avg.composite_score)}`}
                      style={{ width: `${avg.composite_score * 100}%`, height: 6, transition: "width 1.2s cubic-bezier(0.16,1,0.3,1)" }}
                    />
                  </div>
                  <div className="flex justify-between text-[10px] text-text-muted mt-1.5">
                    <span>0%</span>
                    <span className="text-violet-light">Target: 75%+</span>
                    <span>100%</span>
                  </div>
                </div>

                {/* Trend + mode breakdown */}
                <div className="glass rounded-2xl p-6">
                  <div className="flex items-center gap-2 mb-4">
                    <TrendingUp size={14} className="text-cyan" />
                    <h3 className="text-sm font-semibold text-text-primary">Score Trend</h3>
                  </div>
                  <Sparkline values={compositeHistory} />

                  {Object.keys(byMode).length > 0 && (
                    <div className="mt-5 space-y-2 pt-4 border-t border-white/[0.05]">
                      <p className="text-[10px] text-text-muted font-semibold uppercase tracking-wider mb-3">
                        By Retrieval Mode
                      </p>
                      {Object.entries(byMode).map(([mode, scores]) => {
                        const a = scores.reduce((x, y) => x + y, 0) / scores.length;
                        return (
                          <div key={mode} className="flex items-center gap-3">
                            <span className="text-xs text-text-secondary w-14 capitalize font-medium">{mode}</span>
                            <div className="flex-1 score-bar rounded-full">
                              <div className={`score-bar-fill rounded-full ${scoreBg(a)}`}
                                style={{ width: `${a * 100}%`, transition: "width 1s ease" }} />
                            </div>
                            <span className={`text-xs font-mono font-bold ${scoreColor(a)}`}>
                              {(a * 100).toFixed(0)}%
                            </span>
                            <span className="text-[10px] text-text-muted">({scores.length})</span>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              </div>

              {/* History */}
              <div>
                <div className="flex items-center gap-3 mb-4">
                  <h3 className="text-sm font-semibold text-text-primary">Evaluation History</h3>
                  <span className="text-text-muted text-xs">({evals.length} records)</span>
                </div>
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
                  {evals.map((e, i) => (
                    <EvalRow key={e.eval_id} eval={e} index={i} />
                  ))}
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </>
  );
}
