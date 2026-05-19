"use client";

import { FileText, BookOpen, Hash } from "lucide-react";
import { Source } from "@/lib/api";

interface SourceCardProps {
  source: Source;
  index: number;
}

function RelevanceBar({ pct }: { pct: number }) {
  const color =
    pct >= 80 ? "bg-emerald-400" :
    pct >= 60 ? "bg-amber-400" :
    "bg-text-muted";
  const textColor =
    pct >= 80 ? "text-emerald-400" :
    pct >= 60 ? "text-amber-400" :
    "text-text-muted";

  return (
    <div className="flex items-center gap-2 mt-2">
      <div className="flex-1 score-bar rounded-full">
        <div
          className={`score-bar-fill rounded-full transition-all duration-700 ${color}`}
          style={{ width: `${pct}%` }}
        />
      </div>
      <span className={`text-[10px] font-bold font-mono ${textColor}`}>{pct}%</span>
    </div>
  );
}

export default function SourceCard({ source, index }: SourceCardProps) {
  return (
    <div
      className="rounded-xl p-3 border border-white/5 bg-white/[0.02] hover:bg-white/[0.04]
        hover:border-violet/20 transition-all duration-200 animate-fade-up group"
      style={{ animationDelay: `${index * 60}ms` }}
    >
      <div className="flex items-start gap-2">
        {/* Icon */}
        <div className="w-7 h-7 rounded-lg bg-violet/10 flex items-center justify-center flex-shrink-0 mt-0.5
          group-hover:bg-violet/20 transition-colors">
          <FileText size={12} className="text-violet-light" />
        </div>

        <div className="flex-1 min-w-0">
          {/* Header row */}
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-xs font-semibold text-text-primary truncate">
              {source.filename}
            </span>
            <div className="flex items-center gap-1.5 ml-auto flex-shrink-0">
              <span className="flex items-center gap-1 text-[10px] text-text-muted">
                <BookOpen size={9} />
                p.{source.page}
              </span>
              <span className="flex items-center gap-1 text-[10px] text-text-muted">
                <Hash size={9} />
                src {index + 1}
              </span>
            </div>
          </div>

          {/* Preview */}
          <p className="text-[11px] text-text-muted leading-relaxed mt-1 line-clamp-2">
            {source.preview}
          </p>

          {/* Relevance bar */}
          <RelevanceBar pct={source.relevance_pct} />
        </div>
      </div>
    </div>
  );
}
