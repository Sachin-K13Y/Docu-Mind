"use client";

import { useState, useRef, useEffect } from "react";
import { Send, Sparkles, Zap, ArrowUp, Bot } from "lucide-react";
import ReactMarkdown from "react-markdown";
import { askQuestion, Source, RetrievalInfo } from "@/lib/api";
import SourceCard from "./SourceCard";

interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
  chunks_used?: number;
  retrieval_info?: RetrievalInfo;
}

interface ChatBoxProps {
  activeDocumentId?: string;
  activeDocumentName?: string;
  retrievalMode?: "dense" | "hybrid";
  queryMode?: "raw" | "hyde" | "step_back" | "multi_query";
  rerank?: boolean;
}

const SUGGESTED = [
  "What is the main topic of this document?",
  "Summarize the key findings",
  "What conclusions are drawn?",
  "What are the limitations?",
];

// ── Typing indicator ─────────────────────────────────────────────────────────
function TypingIndicator() {
  return (
    <div className="flex justify-start animate-fade-in">
      <div className="flex items-center gap-2 px-4 py-3 rounded-2xl rounded-tl-sm
        bg-white/[0.03] border border-white/[0.07]">
        <div className="flex items-center gap-1.5">
          {[0, 1, 2].map((i) => (
            <div
              key={i}
              className="typing-dot animate-pulse-dot"
              style={{ animationDelay: `${i * 220}ms` }}
            />
          ))}
        </div>
        <span className="text-xs text-text-muted">Thinking…</span>
      </div>
    </div>
  );
}

// ── Retrieval badge ──────────────────────────────────────────────────────────
function RetrievalBadge({ info }: { info: RetrievalInfo }) {
  return (
    <div className="flex items-center gap-1.5 flex-wrap mt-2 px-1">
      <Zap size={10} className="text-text-muted" />
      <span className="pill pill-violet text-[10px]">{info.retrieval_mode}</span>
      {info.query_mode !== "raw" && (
        <span className="pill pill-cyan text-[10px]">{info.query_mode}</span>
      )}
      {info.reranked && (
        <span className="pill pill-amber text-[10px]">reranked</span>
      )}
      {info.primary_query && (
        <span className="text-[10px] text-violet-light">· transformed query</span>
      )}
    </div>
  );
}

// ── Empty state ──────────────────────────────────────────────────────────────
function EmptyState({
  docName,
  docId,
  onSend,
}: {
  docName?: string;
  docId?: string;
  onSend: (q: string) => void;
}) {
  return (
    <div className="flex flex-col items-center justify-center h-full pb-8 px-4 text-center">
      {/* Glowing orb */}
      <div className="relative mb-6">
        <div className="absolute inset-0 rounded-full bg-violet/30 blur-2xl scale-150 animate-pulse" />
        <div className="relative w-16 h-16 rounded-2xl flex items-center justify-center
          bg-gradient-violet glow-violet">
          <Sparkles size={28} className="text-white" />
        </div>
      </div>

      <h2 className="text-xl font-bold font-display gradient-text-warm mb-2">
        DocuMind
      </h2>
      <p className="text-sm text-text-secondary max-w-sm mb-1">
        {docName ? (
          <>Chatting with <span className="text-text-primary font-semibold">{docName}</span></>
        ) : (
          "Upload a document to start asking questions"
        )}
      </p>
      {!docId && (
        <p className="text-xs text-text-muted">
          Supports PDF, DOCX, HTML, code files, and more
        </p>
      )}

      {docId && (
        <div className="mt-6 flex flex-col gap-2 w-full max-w-sm">
          <p className="text-xs text-text-muted mb-1 uppercase tracking-wider font-semibold">Suggested questions</p>
          {SUGGESTED.map((q) => (
            <button
              key={q}
              onClick={() => onSend(q)}
              className="text-left text-sm px-4 py-3 rounded-xl border border-white/[0.07]
                bg-white/[0.02] hover:bg-white/[0.05] hover:border-violet/30
                text-text-secondary hover:text-text-primary transition-all duration-200
                group"
            >
              <span className="group-hover:text-violet-light transition-colors mr-2">→</span>
              {q}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

// ── Main ChatBox ─────────────────────────────────────────────────────────────
export default function ChatBox({
  activeDocumentId,
  activeDocumentName,
  retrievalMode = "dense",
  queryMode = "raw",
  rerank = false,
}: ChatBoxProps) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  // Auto-resize textarea
  useEffect(() => {
    const el = textareaRef.current;
    if (el) {
      el.style.height = "auto";
      el.style.height = `${Math.min(el.scrollHeight, 140)}px`;
    }
  }, [input]);

  const sendMessage = async (question: string) => {
    if (!question.trim() || loading) return;

    const userMsg: Message = { id: Date.now().toString(), role: "user", content: question };
    setMessages((prev) => [...prev, userMsg]);
    setInput("");
    setLoading(true);

    try {
      const res = await askQuestion(question, {
        documentId: activeDocumentId,
        retrieval_mode: retrievalMode,
        query_mode: queryMode,
        rerank,
      });

      setMessages((prev) => [
        ...prev,
        {
          id: (Date.now() + 1).toString(),
          role: "assistant",
          content: res.answer,
          sources: res.sources,
          chunks_used: res.chunks_used,
          retrieval_info: res.retrieval_info,
        },
      ]);
    } catch (err: unknown) {
      setMessages((prev) => [
        ...prev,
        {
          id: (Date.now() + 1).toString(),
          role: "assistant",
          content: `**Error:** ${err instanceof Error ? err.message : "Something went wrong. Make sure the backend is running."}`,
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage(input);
    }
  };

  const advancedActive = retrievalMode === "hybrid" || queryMode !== "raw" || rerank;

  return (
    <div className="flex flex-col h-full">
      {/* ── Chat header ── */}
      <div className="flex items-center justify-between px-5 py-3.5 border-b border-white/[0.06]">
        <div className="flex items-center gap-2.5">
          <div className="w-7 h-7 rounded-lg bg-violet/20 flex items-center justify-center">
            <Bot size={14} className="text-violet-light" />
          </div>
          <div>
            <p className="text-sm font-semibold text-text-primary">
              {activeDocumentName ? (
                <span className="truncate max-w-[200px] block">{activeDocumentName}</span>
              ) : (
                "No document selected"
              )}
            </p>
            {messages.length > 0 && (
              <p className="text-[10px] text-text-muted">{messages.filter(m => m.role === "user").length} messages</p>
            )}
          </div>
        </div>

        {/* Active mode pills */}
        <div className="flex items-center gap-1.5">
          {advancedActive && (
            <div className="flex items-center gap-1">
              <Zap size={10} className="text-violet-light" />
              <span className="text-[10px] text-violet-light font-semibold">Advanced</span>
            </div>
          )}
          {messages.length > 0 && (
            <button
              onClick={() => setMessages([])}
              className="btn-ghost text-[11px] px-2.5 py-1"
            >
              Clear
            </button>
          )}
        </div>
      </div>

      {/* ── Messages ── */}
      <div className="flex-1 overflow-y-auto px-5 py-5 space-y-5">
        {messages.length === 0 ? (
          <EmptyState docName={activeDocumentName} docId={activeDocumentId} onSend={sendMessage} />
        ) : (
          messages.map((msg) => (
            <div
              key={msg.id}
              className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"} animate-fade-up`}
            >
              {msg.role === "user" ? (
                <div className="bubble-user">{msg.content}</div>
              ) : (
                <div className="flex-1 max-w-full">
                  <div className="bubble-ai answer-content">
                    <ReactMarkdown>{msg.content}</ReactMarkdown>
                  </div>

                  {/* Retrieval badge */}
                  {msg.retrieval_info && <RetrievalBadge info={msg.retrieval_info} />}

                  {/* Sources */}
                  {msg.sources && msg.sources.length > 0 && (
                    <div className="mt-3 space-y-1.5">
                      <div className="flex items-center gap-2 px-1">
                        <div className="h-px flex-1 bg-white/[0.05]" />
                        <p className="text-[10px] text-text-muted font-semibold uppercase tracking-wider">
                          {msg.chunks_used} chunks · {msg.sources.length} sources
                        </p>
                        <div className="h-px flex-1 bg-white/[0.05]" />
                      </div>
                      {msg.sources.map((src, i) => (
                        <SourceCard key={i} source={src} index={i} />
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          ))
        )}

        {loading && <TypingIndicator />}
        <div ref={bottomRef} />
      </div>

      {/* ── Input bar ── */}
      <div className="px-4 pb-4 pt-2 border-t border-white/[0.05]">
        <div
          className={`flex items-end gap-3 rounded-2xl border px-4 py-3 transition-all duration-200
            bg-white/[0.03] backdrop-blur-sm
            ${loading || !activeDocumentId
              ? "border-white/[0.05] opacity-60"
              : "border-white/[0.08] focus-within:border-violet/40 focus-within:shadow-glow-violet-sm"
            }`}
        >
          <textarea
            ref={textareaRef}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder={activeDocumentId ? "Ask anything about your document…" : "Upload a document first"}
            disabled={!activeDocumentId || loading}
            rows={1}
            className="flex-1 resize-none bg-transparent text-sm text-text-primary
              placeholder:text-text-muted outline-none py-0.5 max-h-36 disabled:cursor-not-allowed
              leading-relaxed"
            style={{ fontFamily: "inherit" }}
          />
          <button
            onClick={() => sendMessage(input)}
            disabled={!input.trim() || loading || !activeDocumentId}
            className="flex-shrink-0 w-8 h-8 rounded-xl flex items-center justify-center
              transition-all duration-200
              bg-gradient-violet text-white
              disabled:opacity-30 disabled:cursor-not-allowed
              enabled:hover:shadow-glow-violet-sm enabled:hover:scale-105 enabled:active:scale-95"
            aria-label="Send message"
          >
            {loading ? (
              <div className="w-4 h-4 border-2 border-white/30 border-t-white rounded-full animate-spin" />
            ) : (
              <ArrowUp size={15} />
            )}
          </button>
        </div>
        <p className="text-center text-[10px] text-text-muted mt-2">
          ↵ to send · ⇧↵ new line
          {advancedActive && <span className="text-violet-light ml-2">· advanced mode active</span>}
        </p>
      </div>
    </div>
  );
}
