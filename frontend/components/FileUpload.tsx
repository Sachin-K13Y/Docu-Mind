"use client";

import { useCallback, useState } from "react";
import { useDropzone } from "react-dropzone";
import { Upload, CheckCircle2, AlertCircle, Loader2, X, Sparkles } from "lucide-react";
import { uploadDocument, Document } from "@/lib/api";

interface FileUploadProps {
  onDocumentUploaded: (doc: Document) => void;
}

type UploadState = "idle" | "uploading" | "success" | "error";

const SUPPORTED = "PDF · DOCX · HTML · PY · JS/TS · Java · C++ · MD · TXT";

export default function FileUpload({ onDocumentUploaded }: FileUploadProps) {
  const [state, setState] = useState<UploadState>("idle");
  const [message, setMessage] = useState("");
  const [fileName, setFileName] = useState("");
  const [progress, setProgress] = useState(0);

  const handleFile = useCallback(
    async (file: File) => {
      setFileName(file.name);
      setState("uploading");
      setMessage("");
      setProgress(0);

      // Simulate progress
      const tick = setInterval(() => setProgress((p) => Math.min(p + 12, 85)), 300);

      try {
        const result = await uploadDocument(file);
        clearInterval(tick);
        setProgress(100);
        setState("success");
        setMessage(`${result.chunks_created} chunks indexed`);
        onDocumentUploaded({
          id: result.document_id,
          filename: result.filename,
          file_type: result.file_type,
        });
      } catch (err: unknown) {
        clearInterval(tick);
        setState("error");
        setMessage(err instanceof Error ? err.message : "Upload failed");
      }
    },
    [onDocumentUploaded]
  );

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop: (files) => files[0] && handleFile(files[0]),
    accept: {
      "application/pdf": [".pdf"],
      "application/vnd.openxmlformats-officedocument.wordprocessingml.document": [".docx"],
      "text/html": [".html", ".htm"],
      "text/plain": [".txt", ".md", ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".c", ".cpp", ".go", ".rs"],
    },
    maxFiles: 1,
    disabled: state === "uploading",
  });

  const reset = () => { setState("idle"); setMessage(""); setFileName(""); setProgress(0); };

  return (
    <div className="w-full">
      <div
        {...getRootProps()}
        className={`
          relative rounded-xl border-2 border-dashed p-5 text-center cursor-pointer
          transition-all duration-300 overflow-hidden group
          ${isDragActive
            ? "border-violet-light bg-violet-dim scale-[1.01]"
            : state === "success"
            ? "border-emerald-500/50 bg-emerald-500/5"
            : state === "error"
            ? "border-red-500/40 bg-red-500/5"
            : state === "uploading"
            ? "border-violet/40 bg-violet-dim pointer-events-none"
            : "border-white/10 hover:border-violet/50 hover:bg-violet-dim/50"
          }
        `}
        style={{ minHeight: 120 }}
      >
        <input {...getInputProps()} />

        {/* Animated glow on drag */}
        {isDragActive && (
          <div className="absolute inset-0 rounded-xl bg-gradient-to-br from-violet-dim to-cyan-dim opacity-40 animate-pulse" />
        )}

        <div className="relative z-10 flex flex-col items-center gap-2">
          {state === "idle" && (
            <>
              <div className={`w-10 h-10 rounded-xl flex items-center justify-center mb-1
                transition-all duration-300
                ${isDragActive ? "bg-violet/30 glow-violet-sm" : "bg-white/5 group-hover:bg-violet/20"}`}>
                {isDragActive ? (
                  <Sparkles size={20} className="text-violet-light animate-pulse" />
                ) : (
                  <Upload size={18} className="text-text-secondary group-hover:text-violet-light transition-colors" />
                )}
              </div>
              <p className="text-sm font-semibold text-text-primary">
                {isDragActive ? "Drop to upload" : "Upload a document"}
              </p>
              <p className="text-xs text-text-muted">Drag & drop or click to browse</p>
            </>
          )}

          {state === "uploading" && (
            <>
              <Loader2 size={22} className="text-violet-light animate-spin mb-1" />
              <p className="text-sm font-medium text-text-primary truncate max-w-full">{fileName}</p>
              <p className="text-xs text-text-muted">Chunking & indexing…</p>
              <div className="w-full mt-2 score-bar rounded-full">
                <div
                  className="score-bar-fill bg-gradient-violet rounded-full"
                  style={{ width: `${progress}%` }}
                />
              </div>
            </>
          )}

          {state === "success" && (
            <>
              <CheckCircle2 size={22} className="text-emerald-400 mb-1" />
              <p className="text-sm font-semibold text-emerald-300 truncate max-w-full">{fileName}</p>
              <p className="text-xs text-emerald-400/70">{message}</p>
            </>
          )}

          {state === "error" && (
            <>
              <AlertCircle size={22} className="text-red-400 mb-1" />
              <p className="text-sm font-semibold text-red-300">Upload failed</p>
              <p className="text-xs text-red-400/70 line-clamp-2">{message}</p>
            </>
          )}
        </div>
      </div>

      {/* Formats */}
      <p className="text-[10px] text-text-muted mt-2 text-center leading-relaxed">{SUPPORTED}</p>

      {(state === "success" || state === "error") && (
        <button
          onClick={reset}
          className="mt-2 w-full flex items-center justify-center gap-1.5 text-xs text-text-muted
            hover:text-text-primary transition-colors py-1.5 rounded-lg hover:bg-white/5"
        >
          <X size={11} />
          Upload another
        </button>
      )}
    </div>
  );
}
