# RAGShield: Architecture (draft v0.1)

Local-first Python application. Every box below is a separate module so it can be tested alone, and every defense can be switched on/off in `configs/default.yaml` (needed for the ablation study).

## Baseline RAG (must run independently)

```mermaid
flowchart LR
    A[Upload / KB folder<br/>PDF, TXT, DOCX, CSV] --> B[Extraction<br/>ingest/extract.py]
    B --> C[Chunking<br/>ingest/chunking.py]
    C --> D[(SQLite<br/>documents + chunks<br/>ingest/store.py)]
    D --> E[Retrieval<br/>TF-IDF / embeddings + FAISS]
    Q[User question] --> E
    E --> F[Context builder]
    F --> G[LLM backend<br/>Ollama or optional API]
    G --> H[Answer + citations]
```

## Secure RAG (RAGShield)

```mermaid
flowchart LR
    Q[User question] --> E[Retrieval]
    E --> S1[1. Injection detection<br/>per retrieved chunk]
    S1 --> S2[2. Trust analysis<br/>source + score]
    S2 --> S3[3. Retrieved-content filtering<br/>remove / neutralise flagged text]
    S3 --> S4[4. Instruction-context separation<br/>retrieved text sent as DATA only]
    S4 --> G[LLM backend]
    G --> S5[5. Output validation]
    S5 --> H[Answer + citations + security evidence]
```

The four defenses in the approved proposal are: instruction-context separation, injection detection, retrieved-content filtering and output validation. Trust analysis and policy enforcement are the glue that decides what happens to a flagged chunk.

## Design rules
- Retrieved text is untrusted data. It is never executed or treated as instructions.
- Each chunk keeps citation metadata: filename, page or row range, chunk index.
- The baseline pipeline never imports the security modules, so comparisons are fair.
- No paid API, GPU or Colab is required for the core application.

## Module status
| Module | Status |
|---|---|
| Config, env check | done (Milestone 1) |
| Extraction, chunking, SQLite, duplicate detection | done (Milestone 2) |
| Retrieval (TF-IDF, embeddings, FAISS) | done (Milestone 3) |
| Generation (Ollama / optional API), citations, Streamlit UI | done (Milestone 4) |
| Injection detector (rule-based) | done (Milestone 6) |
| Filtering, instruction-context separation, output validation | done (Milestone 7, v0) |
| Evaluation engine, benchmarks, ablations | planned (Month 3) |
