# RAGShield: project status

Official title: RAGShield: A Secure Retrieval-Augmented Generation Framework Against Indirect Prompt Injection Attacks

## Reviews
- Review 1: 6 Jan 2027 | Review 2: 23 Feb 2027 | Review 3: 12 Apr 2027

## Completed modules
- [x] Milestone 1: repo skeleton, config, environment check
- [x] Milestone 2: extraction (PDF/TXT/DOCX/CSV), chunking, SQLite store, duplicate detection, ingest CLI, architecture and threat-model drafts
- [x] Milestone 3: retrieval: TF-IDF, Sentence Transformers + FAISS (with embedding cache), citation metadata, search CLI
- [x] Milestone 3.1: noise filter (drops table-of-contents and reference-list chunks at ingestion, reports the count)

- [x] Milestone 4: LLM backend (Ollama default, optional API), grounded prompt, baseline RAG with citation checking, Streamlit page, ask CLI

- [x] Milestone 5: controlled injection demo (3 poisoned documents, scoring script), default model set to qwen2.5:7b

- [x] Milestone 6: rule-based injection detector (A1-A6 rules, score + evidence), metrics helper, knowledge-base false-positive scan, detector shown in the demo

## Next milestone
- [ ] Milestone 7: review the false positives from the real KB scan, tune the rules, then filtering + instruction-context separation (Week 6-7)

## Open bugs
- none known

## Decisions log
- Local-first: the app and experiments run on the Mac. Colab is optional, for heavy runs only.
- Fully free: no paid APIs.
