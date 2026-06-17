# RAG System — Document Question Answering with Source Citations

A Retrieval-Augmented Generation (RAG) pipeline that runs entirely on free-tier Google Colab GPU. Ask questions in natural language and get grounded answers with source citations and a confidence score — no paid APIs, everything runs locally.

---

## Demo

![Gradio UI Demo](demo.gif)

> *Single-turn QA, multi-turn chat with memory, PDF upload, and pipeline comparison — all running locally on Colab T4 GPU.*

---

## What This Project Does

- Ingests 21 AI news articles and indexes them for semantic search
- Takes a natural language question and retrieves the most relevant document chunks
- Generates a grounded answer using a **local LLM** (Phi-3.5 Mini, 4-bit quantized)
- Shows **source citations** and a **confidence score** for every answer
- Supports **multi-turn conversation** with full history memory
- Detects and refuses to answer questions that cannot be answered from the available documents
- Allows **adding and removing documents** at runtime, including PDF files

---

## Architecture

```
User Question
      │
      ▼
Semantic Cache ──(hit)──► Instant Cached Answer
      │ (miss)
      ▼
Query Expansion  (Multi-Query variant)
      │
      ▼
┌──────────────────────────────────────┐
│            Retrieval Layer           │
│  Dense (FAISS)  +  Sparse (BM25)     │
│    └── Reciprocal Rank Fusion (RRF)  │
└──────────────────────────────────────┘
      │
      ▼
Cross-Encoder Re-ranking
      │
      ▼
Prompt Construction  (context + optional chat history)
      │
      ▼
Phi-3.5 Mini Instruct  (4-bit NF4, local, streaming)
      │
      ▼
Answer  +  Source Citations  +  Confidence Score
```

---

## Features

### Core Pipeline
- **Knowledge base** — 21 AI news articles (May 2023), downloaded automatically from GitHub
- **3 chunking strategies** implemented and compared: Fixed-Size, Recursive, Semantic
- **2 embedding models** benchmarked: `all-MiniLM-L6-v2` vs `bge-small-en-v1.5`
- **2 vector stores**: FAISS (in-memory, fast) + ChromaDB (persistent, metadata filtering)
- **Metadata filtering** — filter by document category, date, or doc ID before retrieval
- **Local LLM** — Microsoft Phi-3.5 Mini Instruct in 4-bit NF4 quantization (~2.5 GB VRAM)

### Advanced Retrieval Techniques

| Technique | Description |
|---|---|
| **Hybrid Search** | Dense embeddings + BM25 sparse retrieval, fused via Reciprocal Rank Fusion |
| **Cross-Encoder Re-ranking** | `ms-marco-MiniLM-L-6-v2` re-scores top-20 candidates for precision |
| **Multi-Query Expansion** | LLM generates 3 query variants; results fused via RRF |
| **Metadata Filtering** | Narrow search by category, date, or doc ID before similarity search |

### Bonus Features
- **Semantic query cache** — cosine similarity matching (threshold 0.92); near-duplicate queries return instantly
- **Streaming responses** — token-by-token generation via `TextIteratorStreamer`; no waiting for the full answer
- **Multi-turn chat with memory** — full conversation history injected into every prompt
- **PDF ingestion** — upload `.pdf` or `.txt` files at runtime and query them immediately
- **Refusal detection** — system identifies unanswerable questions and responds accordingly

---

## Results

### Chunking Strategy Comparison

| Strategy | Total Chunks | Avg Length | Selected |
|---|---|---|---|
| Fixed-Size | ~180 | ~380 chars | ❌ |
| **Recursive** | ~175 | ~390 chars | ✅ |
| Semantic | ~160 | ~420 chars | ❌ |

**Recursive chunking** was selected — it respects natural language boundaries (paragraphs, sentences) while remaining fast and predictable. Fixed-size cuts mid-sentence; semantic is coherent but slower.

### Embedding Model Benchmark

| Metric | all-MiniLM-L6-v2 | BGE-small-en-v1.5 |
|---|---|---|
| Embedding Dimension | 384 | 384 |
| Speed (texts/sec) | 1048.4 | 735.5 |
| Memory (MB) | 86.0 | 146.8 |
| Precision@5 | 0.95 | 0.95 |
| **Selected** | | ✅ |

---

## Model Choice — Why Phi-3.5 Mini Instruct?

| Criterion | Rationale |
|---|---|
| **Size** | 3.8B parameters — fits in Colab T4 with 4-bit NF4 quantization (~2.5 GB VRAM) |
| **Quality** | Outperforms models 2–3× its size on reasoning and instruction-following benchmarks |
| **Grounding** | Stays within provided context; less prone to hallucination than larger generalist models |
| **License** | MIT — freely usable in any project |
| **Compatibility** | Works cleanly with `bitsandbytes` + `device_map='auto'` on Colab |

Alternatives considered and rejected: Gemma-2B (weaker instruction following), Qwen2-1.5B (less accurate on grounding tasks), Mistral-7B (too large for free Colab tier).

---

## How to Run

### 1. Open in Google Colab

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/milanavitkovic/rag-document-qa/blob/main/rag_system.ipynb)


### 2. Set GPU Runtime

```
Runtime → Change runtime type → T4 GPU → Save
```

### 3. Run Cells in Order

| Cell | Description |
|---|---|
| **Cell 1** | Install all dependencies |
| **Cell 2** | Imports and system configuration |
| **Cell 3** | Download 21 AI news articles from GitHub |
| **Cell 4** | Implement and compare 3 chunking strategies |
| **Cell 5** | Benchmark 2 embedding models; select winner |
| **Cell 6** | Build FAISS and ChromaDB vector indexes |
| **Cell 7** | Load Phi-3.5 Mini Instruct in 4-bit NF4 |
| **Cell 8** | Core RAG pipeline (baseline) |
| **Cell 8b** | Semantic query cache |
| **Cell 8d** | Streaming responses |
| **Cell 9** | Hybrid search (Dense + BM25 + RRF) |
| **Cell 10** | Cross-encoder re-ranking |
| **Cell 11** | Multi-query expansion |
| **Cell 12** | Full evaluation framework (20 QA pairs) |
| **Cell 13** | Document admin (add/remove/PDF ingestion) |
| **Cell 14** | Launch Gradio web UI |

### 4. Open the Gradio UI

After Cell 14, a **public share link** appears in the output. Open it in any browser — no installation needed.

---

## Web Interface — 5 Tabs

### Ask
Single-turn question answering with full control:
- Choose retrieval pipeline: Baseline, Hybrid, Reranked, or Multi-Query
- Filter results by document category or date
- Adjust Top-K (how many chunks to retrieve)
- See the answer stream in real time, confidence score, and ranked source list

### Chat
Multi-turn conversation with memory:
- Full conversation history is injected into every prompt
- The model can answer follow-up questions referencing previous answers
- Semantic cache speeds up repeated or similar questions
- Clear conversation with one click

### Admin
Manage the knowledge base at runtime:
- **List** all documents currently in the index
- **Add from file** — upload a `.txt` or `.pdf` file; it is chunked, embedded, and indexed automatically
- **Add manually** — paste text directly with a custom doc ID and category
- **Remove** — delete a document from FAISS, ChromaDB, and BM25 by doc ID

### Evaluation
Run the built-in evaluation suite:
- Select how many questions to evaluate (5, 10, 15, or 20)
- Results show per-question Pass/Fail, refusal behavior, and confidence

### Info
System overview: active model, embedding model, total chunks in index, device (CPU/GPU).

---

## Key Dependencies

```
transformers==4.44.2        # LLM loading and generation
sentence-transformers        # Bi-encoder embedding models
faiss-cpu                    # In-memory vector similarity search
chromadb                     # Persistent vector store with metadata filtering
rank-bm25                    # BM25 sparse keyword retrieval
gradio                       # Web UI (works in Colab via share link)
langchain-text-splitters     # Fixed-size and recursive chunking
pypdf                        # PDF text extraction
bitsandbytes                 # 4-bit NF4 quantization
```

---
