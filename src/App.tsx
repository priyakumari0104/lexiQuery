/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useEffect, useState, useRef } from "react";
import {
  FileText,
  Upload,
  Send,
  ChevronDown,
  ChevronUp,
  AlertCircle,
  CheckCircle2,
  Trash2,
  Plus,
  X,
  Sparkles,
  Layers,
  Tag,
  Calendar,
  DollarSign,
  Mail,
  Percent,
  Network,
  Share2,
  BookOpen,
} from "lucide-react";

interface DocumentItem {
  document_id: string;
  name: string;
  chunks: number;
  created_at: string;
}

interface SourcePassage {
  document: string;
  document_id: string;
  chunk_id: string;
  page: number;
  text: string;
  score: number;
}

interface AskResponse {
  answer: string;
  highlight: string;
  confidence: number;
  question_type: string;
  sources: SourcePassage[];
}

interface EntityData {
  dates: string[];
  money: string[];
  emails: string[];
  phones: string[];
  percentages: string[];
}

interface KeywordItem {
  term: string;
  score: number;
}

interface ChunkNode {
  id: string;
  index: number;
  label: string;
  heading: string;
  page: number;
  sentence_count: number;
  token_count: number;
  top_terms: string[];
  preview: string;
}

interface ChunkEdge {
  source: string;
  target: string;
  similarity: number;
  is_sequential: boolean;
  common_terms: string[];
}

interface ChunkGraphData {
  nodes: ChunkNode[];
  edges: ChunkEdge[];
}

interface ChunkDetail {
  chunk_id: string;
  index: number;
  page: number;
  heading: string;
  text: string;
  sentence_list: string[];
  token_count: number;
  top_terms: string[];
}

interface ChunksResponse {
  document_id: string;
  name: string;
  total_chunks: number;
  chunks: ChunkDetail[];
  graph: ChunkGraphData;
}

export default function App() {
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [selectedDocId, setSelectedDocId] = useState<string>("");
  const [loadingDocs, setLoadingDocs] = useState<boolean>(true);

  // Question & Answer state
  const [question, setQuestion] = useState<string>("");
  const [asking, setAsking] = useState<boolean>(false);
  const [answerResult, setAnswerResult] = useState<AskResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string>("");
  const [successMsg, setSuccessMsg] = useState<string>("");
  const [sourcesOpen, setSourcesOpen] = useState<boolean>(true);

  // Upload modal state
  const [isModalOpen, setIsModalOpen] = useState<boolean>(false);
  const [uploadTab, setUploadTab] = useState<"file" | "text">("file");
  const [fileToUpload, setFileToUpload] = useState<File | null>(null);
  const [customDocName, setCustomDocName] = useState<string>("");
  const [pastedText, setPastedText] = useState<string>("");
  const [uploading, setUploading] = useState<boolean>(false);
  const [uploadError, setUploadError] = useState<string>("");
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Delete confirmation modal state (replaces window.confirm)
  const [docToDelete, setDocToDelete] = useState<DocumentItem | null>(null);
  const [deleting, setDeleting] = useState<boolean>(false);

  // Extracted Chunks & Graph state
  const [chunksResponse, setChunksResponse] = useState<ChunksResponse | null>(
    null,
  );
  const [selectedChunkId, setSelectedChunkId] = useState<string | null>(null);
  const [hoveredEdge, setHoveredEdge] = useState<ChunkEdge | null>(null);
  const [loadingChunks, setLoadingChunks] = useState<boolean>(false);
  const [chunkViewMode, setChunkViewMode] = useState<"graph" | "list">("graph");

  // Extra NLP views state
  const [activeInspectorTab, setActiveInspectorTab] = useState<
    "none" | "chunks" | "summary" | "keywords" | "entities"
  >("chunks");
  const [summaryList, setSummaryList] = useState<string[]>([]);
  const [keywordsList, setKeywordsList] = useState<KeywordItem[]>([]);
  const [entityData, setEntityData] = useState<EntityData | null>(null);
  const [loadingExtra, setLoadingExtra] = useState<boolean>(false);

  // Fetch documents list on load
  const fetchDocuments = async (autoSelectId?: string) => {
    try {
      setLoadingDocs(true);
      const res = await fetch("/documents");
      if (!res.ok) throw new Error("Failed to load documents");
      const data: DocumentItem[] = await res.json();
      setDocuments(data);

      if (autoSelectId && data.some((d) => d.document_id === autoSelectId)) {
        setSelectedDocId(autoSelectId);
      } else if (
        data.length > 0 &&
        (!selectedDocId || !data.some((d) => d.document_id === selectedDocId))
      ) {
        setSelectedDocId(data[0].document_id);
      }
    } catch (err: any) {
      console.error(err);
      setErrorMsg("Could not connect to the backend NLP service.");
    } finally {
      setLoadingDocs(false);
    }
  };

  useEffect(() => {
    fetchDocuments();
  }, []);

  // Fetch chunks and graph data when selected document changes
  const fetchChunksData = async (docId: string) => {
    if (!docId) {
      setChunksResponse(null);
      return;
    }
    setLoadingChunks(true);
    try {
      const res = await fetch(`/documents/${docId}/chunks`);
      if (res.ok) {
        const data: ChunksResponse = await res.json();
        setChunksResponse(data);
        if (data.chunks.length > 0) {
          setSelectedChunkId(data.chunks[0].chunk_id);
        }
      }
    } catch (err) {
      console.error("Failed to load chunks data", err);
    } finally {
      setLoadingChunks(false);
    }
  };

  // Reset QA and load chunks when switching document
  useEffect(() => {
    setAnswerResult(null);
    setErrorMsg("");
    setSuccessMsg("");
    if (selectedDocId) {
      fetchChunksData(selectedDocId);
    } else {
      setChunksResponse(null);
    }
  }, [selectedDocId]);

  // Handle Question Submission
  const handleAsk = async (qOverride?: string) => {
    const qToAsk = (qOverride ?? question).trim();
    if (!qToAsk) return;
    if (!selectedDocId) {
      setErrorMsg("Please select or upload a document first.");
      return;
    }

    setAsking(true);
    setErrorMsg("");
    setSuccessMsg("");
    if (qOverride) setQuestion(qOverride);

    try {
      const res = await fetch("/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          document_id: selectedDocId,
          question: qToAsk,
        }),
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "An error occurred while answering.");
      }

      setAnswerResult(data);
      setSourcesOpen(true);

      // Auto select the source chunk in the graph if available
      if (data.sources && data.sources.length > 0) {
        setSelectedChunkId(data.sources[0].chunk_id);
      }
    } catch (err: any) {
      setErrorMsg(err.message || "Failed to get answer.");
      setAnswerResult(null);
    } finally {
      setAsking(false);
    }
  };

  // Handle Document Upload
  const handleUploadSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setUploadError("");

    const formData = new FormData();

    if (uploadTab === "file") {
      if (!fileToUpload) {
        setUploadError("Please select a PDF, TXT, or MD file to upload.");
        return;
      }
      formData.append("file", fileToUpload);
      formData.append("name", customDocName.trim() || fileToUpload.name);
    } else {
      if (!pastedText.trim()) {
        setUploadError("Please enter or paste document text.");
        return;
      }
      formData.append("text", pastedText.trim());
      formData.append("name", customDocName.trim() || "Pasted Document");
    }

    setUploading(true);
    try {
      const res = await fetch("/upload", {
        method: "POST",
        body: formData,
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Upload failed.");
      }

      setIsModalOpen(false);
      setFileToUpload(null);
      setCustomDocName("");
      setPastedText("");
      setSuccessMsg(
        `Document "${data.name}" processed into ${data.chunks} chunks.`,
      );
      await fetchDocuments(data.document_id);
    } catch (err: any) {
      setUploadError(err.message || "Failed to upload document.");
    } finally {
      setUploading(false);
    }
  };

  // Safe In-UI Document Deletion (no window.confirm)
  const confirmDeleteDocument = async () => {
    if (!docToDelete) return;
    setDeleting(true);
    setErrorMsg("");
    setSuccessMsg("");

    try {
      const res = await fetch(`/documents/${docToDelete.document_id}`, {
        method: "DELETE",
      });
      if (!res.ok) {
        const data = await res.json().catch(() => ({}));
        throw new Error(data.detail || "Failed to delete document");
      }

      const deletedId = docToDelete.document_id;
      const deletedName = docToDelete.name;
      setDocToDelete(null);

      const remaining = documents.filter((d) => d.document_id !== deletedId);
      setDocuments(remaining);

      if (selectedDocId === deletedId) {
        const nextDocId = remaining[0]?.document_id || "";
        setSelectedDocId(nextDocId);
      }
      setSuccessMsg(`Document "${deletedName}" was deleted successfully.`);
    } catch (err: any) {
      setErrorMsg(err.message || "Failed to delete document.");
    } finally {
      setDeleting(false);
    }
  };

  // Load Extra NLP Features
  const handleOpenInspector = async (
    tab: "chunks" | "summary" | "keywords" | "entities",
  ) => {
    if (activeInspectorTab === tab) {
      setActiveInspectorTab("none");
      return;
    }

    setActiveInspectorTab(tab);
    if (!selectedDocId) return;

    if (tab === "chunks") {
      fetchChunksData(selectedDocId);
      return;
    }

    setLoadingExtra(true);
    try {
      if (tab === "summary") {
        const res = await fetch(`/documents/${selectedDocId}/summary`);
        const data = await res.json();
        setSummaryList(data.summary || []);
      } else if (tab === "keywords") {
        const res = await fetch(`/documents/${selectedDocId}/keywords`);
        const data = await res.json();
        setKeywordsList(data.keywords || []);
      } else if (tab === "entities") {
        const res = await fetch(`/documents/${selectedDocId}/entities`);
        const data = await res.json();
        setEntityData(data.entities || null);
      }
    } catch (err) {
      console.error(err);
    } finally {
      setLoadingExtra(false);
    }
  };

  const sampleQuestions = [
    "What is monthly rent?",
    "How much is the security deposit?",
    "What is the notice period?",
    "When is rent due?",
    "Who is the landlord?",
    "What is the capital of France?",
  ];

  const selectedDoc = documents.find((d) => d.document_id === selectedDocId);
  const activeChunkDetail = chunksResponse?.chunks.find(
    (c) => c.chunk_id === selectedChunkId,
  );
  const isSourceChunk = (chunkId: string) => {
    return answerResult?.sources.some((s) => s.chunk_id === chunkId);
  };

  // Compute layout positions for Graph Nodes
  const numNodes = chunksResponse?.graph.nodes.length || 0;
  const graphWidth = 560;
  const graphHeight = 320;
  const centerX = graphWidth / 2;
  const centerY = graphHeight / 2;
  const radius = Math.min(centerX, centerY) - 55;

  const nodePositions = new Map<string, { x: number; y: number }>();
  if (chunksResponse) {
    chunksResponse.graph.nodes.forEach((node, i) => {
      if (numNodes === 1) {
        nodePositions.set(node.id, { x: centerX, y: centerY });
      } else {
        const angle = (2 * Math.PI * i) / numNodes - Math.PI / 2;
        const x = centerX + radius * Math.cos(angle);
        const y = centerY + radius * Math.sin(angle);
        nodePositions.set(node.id, { x, y });
      }
    });
  }

  return (
    <div className="max-w-4xl mx-auto px-4 py-8 text-slate-800">
      {/* Header */}
      <header className="border-b border-slate-200 pb-5 mb-8">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
          <div>
            <h1 className="text-2xl font-bold tracking-tight text-slate-900 flex items-center gap-2">
              <FileText className="w-6 h-6 text-slate-700" />
              Document Question Answering
            </h1>
            <p className="text-sm text-slate-500 mt-1">
              Classical NLP pipeline with BM25, TF-IDF cosine, and rule-based
              extraction in pure Python.
            </p>
          </div>

          <button
            type="button"
            onClick={() => {
              setUploadError("");
              setIsModalOpen(true);
            }}
            className="inline-flex items-center gap-2 bg-slate-900 hover:bg-slate-800 text-white text-sm font-medium px-4 py-2.5 rounded-md shadow-sm transition-colors cursor-pointer self-start sm:self-auto"
          >
            <Plus className="w-4 h-4" />
            Upload Document
          </button>
        </div>

        {/* Document Selector Bar */}
        <div className="mt-5 flex flex-wrap items-center gap-3">
          <label
            htmlFor="doc-selector"
            className="text-xs font-semibold uppercase tracking-wider text-slate-500"
          >
            Current Document:
          </label>
          <div className="relative flex-1 min-w-[240px]">
            <select
              id="doc-selector"
              value={selectedDocId}
              onChange={(e) => setSelectedDocId(e.target.value)}
              disabled={loadingDocs || documents.length === 0}
              className="w-full bg-white border border-slate-300 rounded-md py-2 pl-3 pr-8 text-sm text-slate-800 focus:outline-none focus:ring-2 focus:ring-slate-900 focus:border-slate-900 cursor-pointer disabled:bg-slate-100"
            >
              {documents.length === 0 && (
                <option value="">No documents available</option>
              )}
              {documents.map((doc) => (
                <option key={doc.document_id} value={doc.document_id}>
                  {doc.name} ({doc.chunks} chunks)
                </option>
              ))}
            </select>
          </div>

          {selectedDoc && (
            <button
              type="button"
              onClick={() => setDocToDelete(selectedDoc)}
              title="Delete Document"
              className="p-2 text-slate-500 hover:text-red-600 border border-slate-300 hover:border-red-300 rounded-md transition-colors cursor-pointer bg-white"
            >
              <Trash2 className="w-4 h-4" />
            </button>
          )}
        </div>
      </header>

      {/* Main Content Area */}
      <main className="space-y-6">
        {/* Error notification banner */}
        {errorMsg && (
          <div className="p-3 bg-red-50 border border-red-200 text-red-700 text-sm rounded-md flex items-start gap-2.5">
            <AlertCircle className="w-5 h-5 flex-shrink-0 mt-0.5" />
            <p className="flex-1">{errorMsg}</p>
          </div>
        )}

        {/* Success notification banner */}
        {successMsg && (
          <div className="p-3 bg-emerald-50 border border-emerald-200 text-emerald-700 text-sm rounded-md flex items-start gap-2.5">
            <CheckCircle2 className="w-5 h-5 flex-shrink-0 mt-0.5" />
            <p className="flex-1">{successMsg}</p>
          </div>
        )}

        {/* Question Input Box */}
        <section className="bg-white border border-slate-200 rounded-lg p-5 shadow-xs">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              handleAsk();
            }}
            className="space-y-3"
          >
            <label
              htmlFor="question-input"
              className="block text-sm font-medium text-slate-700"
            >
              Ask a question about the selected document:
            </label>

            <div className="flex gap-2">
              <input
                id="question-input"
                type="text"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="e.g., What is monthly rent? How much is the security deposit?"
                className="flex-1 border border-slate-300 rounded-md px-3.5 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-slate-900 focus:border-slate-900"
                disabled={asking || !selectedDocId}
              />
              <button
                type="submit"
                disabled={asking || !question.trim() || !selectedDocId}
                className="inline-flex items-center gap-1.5 bg-slate-900 hover:bg-slate-800 disabled:bg-slate-300 text-white font-medium text-sm px-5 py-2.5 rounded-md transition-colors cursor-pointer disabled:cursor-not-allowed"
              >
                <Send className="w-4 h-4" />
                {asking ? "Searching..." : "Ask"}
              </button>
            </div>
          </form>

          {/* Quick sample question chips */}
          <div className="mt-4 pt-3 border-t border-slate-100">
            <span className="text-xs text-slate-500 font-medium block mb-2">
              Sample questions:
            </span>
            <div className="flex flex-wrap gap-1.5">
              {sampleQuestions.map((sq) => (
                <button
                  key={sq}
                  type="button"
                  onClick={() => handleAsk(sq)}
                  disabled={asking || !selectedDocId}
                  className="text-xs bg-slate-100 hover:bg-slate-200 active:bg-slate-300 text-slate-700 px-2.5 py-1 rounded transition-colors cursor-pointer border border-slate-200"
                >
                  {sq}
                </button>
              ))}
            </div>
          </div>
        </section>

        {/* Answer Display Card */}
        {answerResult && (
          <section className="bg-white border border-slate-200 rounded-lg p-5 shadow-xs space-y-4">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3">
              <div className="flex items-center gap-2">
                <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Extracted Answer
                </span>
                <span className="text-xs px-2 py-0.5 rounded font-mono bg-slate-100 text-slate-600 border border-slate-200">
                  {answerResult.question_type}
                </span>
              </div>

              {/* Confidence Badge */}
              <div className="flex items-center gap-2">
                <span
                  className={`text-xs font-medium px-2.5 py-1 rounded-full border ${
                    answerResult.confidence >= 0.6
                      ? "bg-emerald-50 text-emerald-700 border-emerald-200"
                      : answerResult.confidence >= 0.3
                        ? "bg-amber-50 text-amber-700 border-amber-200"
                        : "bg-slate-100 text-slate-600 border-slate-200"
                  }`}
                >
                  {Math.round(answerResult.confidence * 100)}% Confidence
                </span>
              </div>
            </div>

            {/* Answer Text */}
            <div className="space-y-3">
              {answerResult.answer ===
              "I couldn't find this in the document." ? (
                <div className="p-4 bg-slate-50 border border-slate-200 rounded-md text-slate-600 text-sm flex items-center gap-2">
                  <AlertCircle className="w-4 h-4 text-slate-400" />
                  <span>I couldn't find this in the document.</span>
                </div>
              ) : (
                <div className="p-4 bg-slate-50 border border-slate-200 rounded-md">
                  <p className="text-slate-900 text-base leading-relaxed font-normal">
                    {answerResult.answer}
                  </p>

                  {/* Highlighted key figure if present */}
                  {/* {answerResult.highlight && (
                    <div className="mt-3 pt-3 border-t border-slate-200 flex items-center gap-2 text-xs">
                      <span className="text-slate-500 font-medium">Extracted Value:</span>
                      <span className="bg-yellow-100 text-yellow-900 font-semibold px-2 py-0.5 rounded border border-yellow-200">
                        {answerResult.highlight}
                      </span>
                    </div>
                  )} */}
                </div>
              )}
            </div>

            {/* Collapsible Source Passage */}
            {answerResult.sources && answerResult.sources.length > 0 && (
              <div className="border border-slate-200 rounded-md overflow-hidden">
                <button
                  type="button"
                  onClick={() => setSourcesOpen(!sourcesOpen)}
                  className="w-full flex items-center justify-between px-3.5 py-2.5 bg-slate-100 hover:bg-slate-200 text-xs font-semibold uppercase tracking-wider text-slate-700 transition-colors cursor-pointer"
                >
                  <span>
                    Source Passage ({answerResult.sources.length} chunk
                    {answerResult.sources.length > 1 ? "s" : ""})
                  </span>
                  {sourcesOpen ? (
                    <ChevronUp className="w-4 h-4" />
                  ) : (
                    <ChevronDown className="w-4 h-4" />
                  )}
                </button>

                {sourcesOpen && (
                  <div className="p-4 bg-white divide-y divide-slate-100 space-y-3">
                    {answerResult.sources.map((src, idx) => (
                      <div
                        key={src.chunk_id || idx}
                        className={idx > 0 ? "pt-3" : ""}
                      >
                        <div className="flex items-center justify-between text-xs text-slate-500 mb-1.5">
                          <span className="font-medium text-slate-700">
                            Page {src.page} &bull; Chunk:{" "}
                            <span className="font-mono">{src.chunk_id}</span>
                          </span>
                          <span>Score: {src.score}</span>
                        </div>
                        <p className="text-xs text-slate-600 bg-slate-50 p-2.5 rounded border border-slate-100 leading-relaxed font-mono">
                          {src.text}
                        </p>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </section>
        )}

        {/* Chunks Graph & NLP Properties Section */}
        {selectedDoc && (
          <section className="bg-white border border-slate-200 rounded-lg p-5 shadow-xs space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between pb-3 border-b border-slate-100 gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
                  <Network className="w-4 h-4 text-slate-700" />
                  Extracted Chunks & NLP Similarity Graph
                </h3>
                <p className="text-xs text-slate-500 mt-0.5">
                  Visualizes chunk relationships using TF-IDF cosine
                  similarities and sentence boundaries.
                </p>
              </div>

              {/* View Switcher */}
              <div className="flex items-center gap-1.5 self-start sm:self-auto">
                <button
                  type="button"
                  onClick={() => setChunkViewMode("graph")}
                  className={`text-xs px-2.5 py-1 rounded font-medium border transition-colors cursor-pointer ${
                    chunkViewMode === "graph"
                      ? "bg-slate-900 text-white border-slate-900"
                      : "bg-white text-slate-600 border-slate-200 hover:bg-slate-50"
                  }`}
                >
                  <Share2 className="w-3 h-3 inline mr-1" />
                  Graph View
                </button>
                <button
                  type="button"
                  onClick={() => setChunkViewMode("list")}
                  className={`text-xs px-2.5 py-1 rounded font-medium border transition-colors cursor-pointer ${
                    chunkViewMode === "list"
                      ? "bg-slate-900 text-white border-slate-900"
                      : "bg-white text-slate-600 border-slate-200 hover:bg-slate-50"
                  }`}
                >
                  <BookOpen className="w-3 h-3 inline mr-1" />
                  Chunk List ({chunksResponse?.chunks.length || 0})
                </button>
              </div>
            </div>

            {loadingChunks ? (
              <p className="text-xs text-slate-500 py-6 text-center">
                Loading chunk graph...
              </p>
            ) : chunksResponse && chunksResponse.graph.nodes.length > 0 ? (
              <div>
                {chunkViewMode === "graph" ? (
                  <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
                    {/* SVG Similarity Graph Canvas */}
                    <div className="lg:col-span-7 bg-slate-50 border border-slate-200 rounded-lg p-2 flex flex-col items-center justify-center relative overflow-hidden">
                      <svg
                        viewBox={`0 0 ${graphWidth} ${graphHeight}`}
                        className="w-full h-auto max-h-[340px]"
                      >
                        {/* Edges */}
                        {chunksResponse.graph.edges.map((edge, idx) => {
                          const p1 = nodePositions.get(edge.source);
                          const p2 = nodePositions.get(edge.target);
                          if (!p1 || !p2) return null;

                          const isHovered =
                            hoveredEdge?.source === edge.source &&
                            hoveredEdge?.target === edge.target;
                          const strokeWidth = Math.max(
                            1.5,
                            edge.similarity * 5,
                          );
                          const strokeColor = isHovered
                            ? "#2563eb"
                            : edge.is_sequential
                              ? "#cbd5e1"
                              : "#94a3b8";

                          return (
                            <g key={`edge-${idx}`}>
                              <line
                                x1={p1.x}
                                y1={p1.y}
                                x2={p2.x}
                                y2={p2.y}
                                stroke={strokeColor}
                                strokeWidth={
                                  isHovered ? strokeWidth + 2 : strokeWidth
                                }
                                strokeDasharray={
                                  edge.is_sequential ? undefined : "4 3"
                                }
                                className="cursor-pointer transition-all"
                                onMouseEnter={() => setHoveredEdge(edge)}
                                onMouseLeave={() => setHoveredEdge(null)}
                              />
                            </g>
                          );
                        })}

                        {/* Nodes */}
                        {chunksResponse.graph.nodes.map((node) => {
                          const pos = nodePositions.get(node.id);
                          if (!pos) return null;
                          const isSelected = selectedChunkId === node.id;
                          const isSource = isSourceChunk(node.id);

                          return (
                            <g
                              key={node.id}
                              transform={`translate(${pos.x}, ${pos.y})`}
                              onClick={() => setSelectedChunkId(node.id)}
                              className="cursor-pointer"
                            >
                              {/* Source pulse glow */}
                              {isSource && (
                                <circle
                                  r="26"
                                  className="fill-emerald-100 stroke-emerald-400 stroke-2 animate-pulse"
                                />
                              )}

                              <circle
                                r={isSelected ? "22" : "18"}
                                fill={
                                  isSource
                                    ? "#10b981"
                                    : isSelected
                                      ? "#0f172a"
                                      : "#ffffff"
                                }
                                stroke={
                                  isSource
                                    ? "#059669"
                                    : isSelected
                                      ? "#0f172a"
                                      : "#64748b"
                                }
                                strokeWidth={isSelected ? "2.5" : "1.5"}
                                className="transition-all"
                              />

                              <text
                                textAnchor="middle"
                                dy="0.35em"
                                fontSize="11"
                                fontWeight="600"
                                fill={
                                  isSource || isSelected ? "#ffffff" : "#334155"
                                }
                              >
                                C{node.index + 1}
                              </text>

                              {/* Label underneath */}
                              <text
                                textAnchor="middle"
                                y="30"
                                fontSize="10"
                                fill="#475569"
                                className="select-none font-medium"
                              >
                                {node.heading
                                  ? node.heading.slice(0, 14)
                                  : `Chunk ${node.index + 1}`}
                              </text>
                            </g>
                          );
                        })}
                      </svg>

                      {/* Edge Tooltip */}
                      {hoveredEdge && (
                        <div className="absolute bottom-2 left-2 right-2 bg-slate-900/90 text-white text-[11px] px-3 py-1.5 rounded shadow-md pointer-events-none flex items-center justify-between">
                          <span>
                            Cosine Similarity: <b>{hoveredEdge.similarity}</b>
                          </span>
                          {hoveredEdge.common_terms.length > 0 && (
                            <span>
                              Shared Terms:{" "}
                              <b>{hoveredEdge.common_terms.join(", ")}</b>
                            </span>
                          )}
                        </div>
                      )}

                      <div className="w-full text-center text-[10px] text-slate-500 pt-1 border-t border-slate-200">
                        Click any node to inspect its sentences & TF-IDF vectors
                        &bull; Dashed lines show semantic cosine similarity
                      </div>
                    </div>

                    {/* Inspected Chunk NLP Properties */}
                    <div className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-4 space-y-3">
                      {activeChunkDetail ? (
                        <>
                          <div className="flex items-center justify-between pb-2 border-b border-slate-100">
                            <div>
                              <span className="text-xs font-bold text-slate-900">
                                Chunk {activeChunkDetail.index + 1}
                              </span>
                              <span className="text-[11px] text-slate-500 ml-2">
                                Page {activeChunkDetail.page} &bull;{" "}
                                {activeChunkDetail.token_count} tokens
                              </span>
                            </div>
                            {isSourceChunk(activeChunkDetail.chunk_id) && (
                              <span className="bg-emerald-100 text-emerald-800 text-[10px] font-semibold px-2 py-0.5 rounded border border-emerald-200">
                                Answer Source
                              </span>
                            )}
                          </div>

                          {activeChunkDetail.heading && (
                            <div>
                              <span className="text-[10px] uppercase font-semibold text-slate-400 block">
                                Heading Context
                              </span>
                              <p className="text-xs font-semibold text-slate-800">
                                {activeChunkDetail.heading}
                              </p>
                            </div>
                          )}

                          <div>
                            <span className="text-[10px] uppercase font-semibold text-slate-400 block mb-1">
                              Top Chunk TF-IDF Terms
                            </span>
                            <div className="flex flex-wrap gap-1">
                              {activeChunkDetail.top_terms.map((t) => (
                                <span
                                  key={t}
                                  className="text-[11px] bg-slate-100 text-slate-700 px-2 py-0.5 rounded font-mono border border-slate-200"
                                >
                                  {t}
                                </span>
                              ))}
                            </div>
                          </div>

                          <div>
                            <span className="text-[10px] uppercase font-semibold text-slate-400 block mb-1">
                              Sentence Breakdown (
                              {activeChunkDetail.sentence_list.length}{" "}
                              sentences)
                            </span>
                            <div className="space-y-1.5 max-h-44 overflow-y-auto text-xs text-slate-700 pr-1">
                              {activeChunkDetail.sentence_list.map((s, idx) => (
                                <div
                                  key={idx}
                                  className="p-1.5 bg-slate-50 border border-slate-100 rounded text-[11px] leading-relaxed"
                                >
                                  <span className="font-semibold text-slate-400 mr-1.5">
                                    #{idx + 1}
                                  </span>
                                  {s}
                                </div>
                              ))}
                            </div>
                          </div>
                        </>
                      ) : (
                        <p className="text-xs text-slate-400 text-center py-8">
                          Select a chunk node to view its NLP details
                        </p>
                      )}
                    </div>
                  </div>
                ) : (
                  /* List View of Extracted Chunks */
                  <div className="space-y-3 max-h-96 overflow-y-auto pr-1">
                    {chunksResponse.chunks.map((c) => (
                      <div
                        key={c.chunk_id}
                        className={`p-3.5 rounded-lg border text-xs space-y-2 transition-colors ${
                          isSourceChunk(c.chunk_id)
                            ? "bg-emerald-50/50 border-emerald-300"
                            : selectedChunkId === c.chunk_id
                              ? "bg-slate-50 border-slate-400"
                              : "bg-white border-slate-200 hover:border-slate-300"
                        }`}
                      >
                        <div className="flex items-center justify-between font-semibold">
                          <span className="text-slate-900">
                            Chunk {c.index + 1}: {c.heading || "General"}
                          </span>
                          <span className="text-slate-500 font-mono text-[11px]">
                            Page {c.page} &bull; {c.sentence_list.length}{" "}
                            sentences &bull; {c.token_count} tokens
                          </span>
                        </div>
                        <p className="text-slate-600 font-mono text-[11px] bg-slate-50 p-2 rounded border border-slate-100 leading-relaxed">
                          {c.text}
                        </p>
                        <div className="flex flex-wrap items-center gap-1.5 pt-1">
                          <span className="text-[10px] text-slate-400">
                            Keywords:
                          </span>
                          {c.top_terms.map((t) => (
                            <span
                              key={t}
                              className="bg-slate-100 text-slate-700 px-1.5 py-0.5 rounded font-mono text-[10px]"
                            >
                              {t}
                            </span>
                          ))}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              <p className="text-xs text-slate-500 py-4 text-center">
                No chunks available for this document.
              </p>
            )}
          </section>
        )}

        {/* Extra NLP Inspector Tabs (Keywords, Summary, Entities) */}
        {selectedDoc && (
          <section className="bg-white border border-slate-200 rounded-lg p-4 shadow-xs">
            <div className="flex items-center justify-between border-b border-slate-100 pb-2 mb-3">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Document NLP Analysis
              </span>
              <div className="flex gap-1.5">
                <button
                  type="button"
                  onClick={() => handleOpenInspector("keywords")}
                  className={`text-xs px-2.5 py-1 rounded font-medium border transition-colors cursor-pointer ${
                    activeInspectorTab === "keywords"
                      ? "bg-slate-900 text-white border-slate-900"
                      : "bg-white text-slate-600 border-slate-200 hover:bg-slate-50"
                  }`}
                >
                  <Tag className="w-3 h-3 inline mr-1" />
                  Top Keywords
                </button>
                <button
                  type="button"
                  onClick={() => handleOpenInspector("summary")}
                  className={`text-xs px-2.5 py-1 rounded font-medium border transition-colors cursor-pointer ${
                    activeInspectorTab === "summary"
                      ? "bg-slate-900 text-white border-slate-900"
                      : "bg-white text-slate-600 border-slate-200 hover:bg-slate-50"
                  }`}
                >
                  <Sparkles className="w-3 h-3 inline mr-1" />
                  TextRank Summary
                </button>
                <button
                  type="button"
                  onClick={() => handleOpenInspector("entities")}
                  className={`text-xs px-2.5 py-1 rounded font-medium border transition-colors cursor-pointer ${
                    activeInspectorTab === "entities"
                      ? "bg-slate-900 text-white border-slate-900"
                      : "bg-white text-slate-600 border-slate-200 hover:bg-slate-50"
                  }`}
                >
                  <Layers className="w-3 h-3 inline mr-1" />
                  Entities
                </button>
              </div>
            </div>

            {loadingExtra && (
              <p className="text-xs text-slate-500 py-3 text-center">
                Processing NLP analysis...
              </p>
            )}

            {/* Keywords View */}
            {!loadingExtra && activeInspectorTab === "keywords" && (
              <div className="py-2">
                <p className="text-xs text-slate-500 mb-2">
                  Top 10 TF-IDF terms across the document:
                </p>
                <div className="flex flex-wrap gap-2">
                  {keywordsList.map((kw) => (
                    <span
                      key={kw.term}
                      className="inline-flex items-center gap-1.5 text-xs bg-slate-100 text-slate-800 px-2.5 py-1 rounded border border-slate-200 font-mono"
                    >
                      <span className="font-semibold">{kw.term}</span>
                      <span className="text-slate-500 text-[10px]">
                        ({kw.score})
                      </span>
                    </span>
                  ))}
                </div>
              </div>
            )}

            {/* Summary View */}
            {!loadingExtra && activeInspectorTab === "summary" && (
              <div className="py-2 space-y-2">
                <p className="text-xs text-slate-500 mb-1">
                  Extractive summary (5 most central sentences via TextRank
                  graph power iteration):
                </p>
                <ol className="list-decimal list-inside space-y-1.5 text-xs text-slate-700 bg-slate-50 p-3 rounded border border-slate-200">
                  {summaryList.map((s, idx) => (
                    <li key={idx} className="leading-relaxed">
                      {s}
                    </li>
                  ))}
                </ol>
              </div>
            )}

            {/* Entities View */}
            {!loadingExtra &&
              activeInspectorTab === "entities" &&
              entityData && (
                <div className="py-2 grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
                  <div className="bg-slate-50 p-3 rounded border border-slate-200">
                    <div className="font-semibold text-slate-700 flex items-center gap-1 mb-1.5">
                      <DollarSign className="w-3.5 h-3.5 text-emerald-600" />{" "}
                      Money & Amounts
                    </div>
                    {entityData.money.length ? (
                      <div className="flex flex-wrap gap-1">
                        {entityData.money.map((m) => (
                          <span
                            key={m}
                            className="bg-emerald-100 text-emerald-800 px-1.5 py-0.5 rounded font-mono"
                          >
                            {m}
                          </span>
                        ))}
                      </div>
                    ) : (
                      <span className="text-slate-400">None detected</span>
                    )}
                  </div>

                  <div className="bg-slate-50 p-3 rounded border border-slate-200">
                    <div className="font-semibold text-slate-700 flex items-center gap-1 mb-1.5">
                      <Calendar className="w-3.5 h-3.5 text-blue-600" /> Dates &
                      Durations
                    </div>
                    {entityData.dates.length ? (
                      <div className="flex flex-wrap gap-1">
                        {entityData.dates.map((d) => (
                          <span
                            key={d}
                            className="bg-blue-100 text-blue-800 px-1.5 py-0.5 rounded font-mono"
                          >
                            {d}
                          </span>
                        ))}
                      </div>
                    ) : (
                      <span className="text-slate-400">None detected</span>
                    )}
                  </div>

                  <div className="bg-slate-50 p-3 rounded border border-slate-200">
                    <div className="font-semibold text-slate-700 flex items-center gap-1 mb-1.5">
                      <Mail className="w-3.5 h-3.5 text-purple-600" /> Emails &
                      Contacts
                    </div>
                    {entityData.emails.length ? (
                      <div className="flex flex-wrap gap-1">
                        {entityData.emails.map((e) => (
                          <span
                            key={e}
                            className="bg-purple-100 text-purple-800 px-1.5 py-0.5 rounded font-mono"
                          >
                            {e}
                          </span>
                        ))}
                      </div>
                    ) : (
                      <span className="text-slate-400">None detected</span>
                    )}
                  </div>

                  <div className="bg-slate-50 p-3 rounded border border-slate-200">
                    <div className="font-semibold text-slate-700 flex items-center gap-1 mb-1.5">
                      <Percent className="w-3.5 h-3.5 text-amber-600" />{" "}
                      Percentages
                    </div>
                    {entityData.percentages.length ? (
                      <div className="flex flex-wrap gap-1">
                        {entityData.percentages.map((p) => (
                          <span
                            key={p}
                            className="bg-amber-100 text-amber-800 px-1.5 py-0.5 rounded font-mono"
                          >
                            {p}
                          </span>
                        ))}
                      </div>
                    ) : (
                      <span className="text-slate-400">None detected</span>
                    )}
                  </div>
                </div>
              )}
          </section>
        )}
      </main>

      {/* Upload Document Modal */}
      {isModalOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 backdrop-blur-xs p-4">
          <div className="bg-white rounded-lg shadow-xl max-w-lg w-full border border-slate-200 overflow-hidden">
            <div className="flex items-center justify-between px-5 py-3.5 border-b border-slate-200">
              <h2 className="text-base font-semibold text-slate-800">
                Upload Document
              </h2>
              <button
                type="button"
                onClick={() => setIsModalOpen(false)}
                className="text-slate-400 hover:text-slate-600 p-1 cursor-pointer"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {/* Modal Tabs */}
            <div className="flex border-b border-slate-200 bg-slate-50">
              <button
                type="button"
                onClick={() => setUploadTab("file")}
                className={`flex-1 py-2.5 text-xs font-semibold text-center cursor-pointer transition-colors ${
                  uploadTab === "file"
                    ? "bg-white text-slate-900 border-b-2 border-slate-900"
                    : "text-slate-500 hover:text-slate-700"
                }`}
              >
                Upload File (PDF / TXT / MD)
              </button>
              <button
                type="button"
                onClick={() => setUploadTab("text")}
                className={`flex-1 py-2.5 text-xs font-semibold text-center cursor-pointer transition-colors ${
                  uploadTab === "text"
                    ? "bg-white text-slate-900 border-b-2 border-slate-900"
                    : "text-slate-500 hover:text-slate-700"
                }`}
              >
                Paste Text
              </button>
            </div>

            <form onSubmit={handleUploadSubmit} className="p-5 space-y-4">
              {uploadError && (
                <div className="p-3 bg-red-50 border border-red-200 text-red-700 text-xs rounded-md flex items-start gap-2">
                  <AlertCircle className="w-4 h-4 flex-shrink-0 mt-0.5" />
                  <p>{uploadError}</p>
                </div>
              )}

              <div>
                <label className="block text-xs font-medium text-slate-700 mb-1">
                  Document Title (Optional)
                </label>
                <input
                  type="text"
                  value={customDocName}
                  onChange={(e) => setCustomDocName(e.target.value)}
                  placeholder="e.g., Commercial Lease 2026"
                  className="w-full border border-slate-300 rounded-md px-3 py-2 text-sm focus:outline-none focus:ring-1 focus:ring-slate-900"
                />
              </div>

              {uploadTab === "file" ? (
                <div>
                  <label className="block text-xs font-medium text-slate-700 mb-1">
                    Select File (.pdf, .txt, .md, .csv)
                  </label>
                  <div
                    onClick={() => fileInputRef.current?.click()}
                    className="border-2 border-dashed border-slate-300 hover:border-slate-400 rounded-lg p-6 text-center cursor-pointer bg-slate-50 hover:bg-slate-100 transition-colors"
                  >
                    <Upload className="w-8 h-8 text-slate-400 mx-auto mb-2" />
                    {fileToUpload ? (
                      <p className="text-sm font-medium text-slate-800">
                        {fileToUpload.name}
                      </p>
                    ) : (
                      <p className="text-xs text-slate-500">
                        Click or drag a PDF or text file here (max 10 MB)
                      </p>
                    )}
                    <input
                      ref={fileInputRef}
                      type="file"
                      accept=".pdf,.txt,.md,.csv"
                      onChange={(e) => {
                        if (e.target.files && e.target.files[0]) {
                          setFileToUpload(e.target.files[0]);
                        }
                      }}
                      className="hidden"
                    />
                  </div>
                </div>
              ) : (
                <div>
                  <label className="block text-xs font-medium text-slate-700 mb-1">
                    Paste Document Text
                  </label>
                  <textarea
                    rows={6}
                    value={pastedText}
                    onChange={(e) => setPastedText(e.target.value)}
                    placeholder="Paste agreement, terms, or article text here..."
                    className="w-full border border-slate-300 rounded-md p-3 text-sm focus:outline-none focus:ring-1 focus:ring-slate-900"
                  />
                </div>
              )}

              <div className="flex justify-end gap-2 pt-2 border-t border-slate-100">
                <button
                  type="button"
                  onClick={() => setIsModalOpen(false)}
                  className="px-3 py-2 text-xs font-medium text-slate-600 hover:text-slate-800 cursor-pointer"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={uploading}
                  className="bg-slate-900 hover:bg-slate-800 disabled:bg-slate-300 text-white text-xs font-medium px-4 py-2 rounded-md transition-colors cursor-pointer"
                >
                  {uploading ? "Processing NLP..." : "Upload & Process"}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Safe In-UI Delete Confirmation Modal */}
      {docToDelete && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 backdrop-blur-xs p-4">
          <div className="bg-white rounded-lg shadow-xl max-w-sm w-full border border-slate-200 p-5 space-y-4">
            <div className="flex items-start gap-3">
              <div className="p-2 bg-red-50 text-red-600 rounded-full">
                <Trash2 className="w-5 h-5" />
              </div>
              <div className="flex-1">
                <h3 className="text-sm font-bold text-slate-900">
                  Delete Document
                </h3>
                <p className="text-xs text-slate-600 mt-1">
                  Are you sure you want to permanently delete{" "}
                  <b>"{docToDelete.name}"</b> and all its indexed chunks?
                </p>
              </div>
            </div>

            <div className="flex justify-end gap-2 pt-2 border-t border-slate-100">
              <button
                type="button"
                disabled={deleting}
                onClick={() => setDocToDelete(null)}
                className="px-3 py-1.5 text-xs font-medium text-slate-600 hover:text-slate-800 border border-slate-200 rounded-md cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={deleting}
                onClick={confirmDeleteDocument}
                className="bg-red-600 hover:bg-red-700 disabled:bg-red-300 text-white text-xs font-medium px-4 py-1.5 rounded-md transition-colors cursor-pointer"
              >
                {deleting ? "Deleting..." : "Yes, Delete"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
