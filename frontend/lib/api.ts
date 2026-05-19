const BASE_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export interface Document {
  id: string;
  filename: string;
  file_type?: string;
}

export interface Source {
  filename: string;
  page: number;
  relevance_pct: number;
  preview: string;
}

export interface RetrievalInfo {
  retrieval_mode: string;
  query_mode: string;
  transformation: string;
  reranked: boolean;
  chunks_before_rerank: number;
  primary_query?: string;
}

export interface ChatResponse {
  answer: string;
  sources: Source[];
  chunks_used: number;
  retrieval_info: RetrievalInfo;
}

export interface ChatOptions {
  documentId?: string;
  retrieval_mode?: "dense" | "hybrid";
  query_mode?: "raw" | "hyde" | "step_back" | "multi_query";
  rerank?: boolean;
  top_k?: number;
}

export interface UploadResponse {
  document_id: string;
  filename: string;
  file_type: string;
  chunks_created: number;
  status: string;
}

export interface EvalMetrics {
  faithfulness: number;
  answer_relevancy: number;
  context_precision: number;
  context_recall: number | null;
  composite_score: number;
}

export interface EvalResult {
  eval_id: string;
  timestamp: string;
  question: string;
  answer_preview: string;
  num_chunks: number;
  retrieval_mode: string;
  query_mode: string;
  reranked: boolean;
  metrics: EvalMetrics;
}

export interface ChunkingBenchmarkResult {
  strategy: string;
  num_chunks: number;
  avg_chunk_words: number;
  std_chunk_words: number;
  min_chunk_words: number;
  max_chunk_words: number;
  estimated_tokens: number;
  overlap_pct: number;
  semantic_coherence: number;
  sample_chunks: string[];
  error?: string;
}

// ─── Upload ───────────────────────────────────────────────────────────────────

export async function uploadDocument(file: File): Promise<UploadResponse> {
  const form = new FormData();
  form.append("file", file);

  const res = await fetch(`${BASE_URL}/upload`, {
    method: "POST",
    body: form,
  });

  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.detail || "Upload failed");
  }

  return res.json();
}

// ─── Chat ─────────────────────────────────────────────────────────────────────

export async function askQuestion(
  question: string,
  options: ChatOptions = {}
): Promise<ChatResponse> {
  const res = await fetch(`${BASE_URL}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question,
      document_id: options.documentId,
      retrieval_mode: options.retrieval_mode ?? "dense",
      query_mode: options.query_mode ?? "raw",
      rerank: options.rerank ?? false,
      top_k: options.top_k ?? 5,
    }),
  });

  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.detail || "Chat failed");
  }

  return res.json();
}

// ─── Documents ────────────────────────────────────────────────────────────────

export async function fetchDocuments(): Promise<Document[]> {
  const res = await fetch(`${BASE_URL}/documents`);
  if (!res.ok) throw new Error("Failed to fetch documents");
  const data = await res.json();
  return data.documents;
}

export async function deleteDocument(docId: string): Promise<void> {
  const res = await fetch(`${BASE_URL}/documents/${docId}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error("Failed to delete document");
}

// ─── Evaluation ───────────────────────────────────────────────────────────────

export async function fetchEvalHistory(): Promise<EvalResult[]> {
  const res = await fetch(`${BASE_URL}/eval-history`);
  if (!res.ok) throw new Error("Failed to fetch eval history");
  const data = await res.json();
  return data.evaluations;
}

export async function submitEvaluation(params: {
  question: string;
  answer: string;
  context_chunks: { text: string }[];
  reference_answer?: string;
  retrieval_mode: string;
  query_mode: string;
  reranked: boolean;
}): Promise<EvalResult> {
  const res = await fetch(`${BASE_URL}/evaluate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });

  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.detail || "Evaluation failed");
  }

  return res.json();
}

// ─── Chunking Benchmark ───────────────────────────────────────────────────────

export async function benchmarkChunking(text: string): Promise<{
  strategies: ChunkingBenchmarkResult[];
  text_word_count: number;
}> {
  const res = await fetch(`${BASE_URL}/benchmark-chunking`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });

  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.detail || "Benchmark failed");
  }

  return res.json();
}
