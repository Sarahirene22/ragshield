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

- [x] Milestone 6.1: two detector rule bugs fixed (known false positives), optional descriptive discount
- [x] Milestone 7: secure pipeline v0: selective sentence filtering, instruction-context separation, output validation, per-defense switches, security evidence, baseline vs protected comparison (script and web page)

- [x] Milestone 8: MITRE ATT&CK Enterprise added to the knowledge base (fetch script, one block per technique), block-aware chunking for structured text files

- [x] Milestone 8.1: evidence panel no longer says "filtered"/"nothing suspicious" when those defenses are off; demo output shows whether the poisoned passage reached the model; MITRE citations show the technique (e.g. T1003 OS Credential Dumping)

- [x] Milestone 9: presentable architecture diagram (PNG/SVG) and threat model v0.2 with defense-to-attack coverage and limitations

- [x] Milestone 9.1: full-project architecture diagram (built vs planned) added to docs

- [x] Milestone 9.2: `ask.py --protected` prints which passages were flagged and which sentences were removed

- [x] Milestone 9.3: demo and scan warn about leftover uploads/demo files (they had contaminated earlier demo numbers); demo stops unless --allow-extra

- [x] Milestone 9.5: passages cut off at a PDF page end are trimmed and marked, so the model no longer echoes half words (for example the "and de" fragment)

## Next milestone
- [ ] Review 1 package: demo script, presentable diagram and threat model, slides/report; then Month 3 evaluation

## Honest notes
- KB scan before any rule changes: 9 of 819 chunks flagged (1.10%), mostly attack descriptions in OWASP. Keep this as the "before" figure; do not tune further on this KB.
- The 3-attack demo is not a benchmark. Earlier qwen2.5:7b '1 of 3' runs had a leftover poisoned upload in the knowledge base and are not valid. Clean runs: qwen2.5:7b and llama3.2:3b both give baseline 2 of 3, protected 0 of 3. Clean knowledge base false alarms: 6 of 1,345 chunks (0.45%), all attack descriptions.

## Open bugs
- none known

## Decisions log
- Local-first: the app and experiments run on the Mac. Colab is optional, for heavy runs only.
- Fully free: no paid APIs.
