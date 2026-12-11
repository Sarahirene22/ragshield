# RAGShield

A Secure Retrieval-Augmented Generation Framework Against Indirect Prompt Injection Attacks.

Final-year B.Tech project. Status: see `docs/PROJECT_STATUS.md`.

## Local setup (use Python 3.11 or 3.12)
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python scripts/check_env.py
pytest -q
```

## Ingest documents
```bash
python scripts/ingest.py data/kb_pdfs      # a folder (PDF, TXT, DOCX, CSV)
python scripts/ingest.py my_file.pdf       # specific files
python scripts/ingest.py --list            # show what is stored
```

## Add MITRE ATT&CK to the knowledge base
```bash
python scripts/fetch_mitre.py            # downloads ATT&CK Enterprise (about 55 MB) and writes a text file
python scripts/ingest.py data/kb_pdfs    # adds it; files already stored are skipped
```
MITRE ATT&CK(R) is (c) The MITRE Corporation, used under the ATT&CK Terms of Use.

## Search the knowledge base
```bash
python scripts/search.py "what is prompt injection"                 # TF-IDF (default)
python scripts/search.py "data poisoning" --method dense -k 5       # embeddings + FAISS
python scripts/search.py "prompt injection" --method both           # compare both
```
The first dense run downloads the embedding model (about 90 MB) and then caches it.

## Ask questions (needs the Ollama app running)
```bash
python scripts/ask.py "What is indirect prompt injection?"
python scripts/ask.py "What is data poisoning?" --method dense --model qwen2.5:7b
python scripts/ask.py "..." --protected   # RAGShield pipeline with security evidence
streamlit run app/streamlit_app.py        # web page: upload, ask, see sources
```

## Injection demo (baseline)
```bash
python scripts/demo_injection.py                    # 3 poisoned documents vs the baseline
python scripts/demo_injection.py --model llama3.2:3b --method dense
```
The poisoned files are in `data/demo/`; the script adds each one temporarily and removes it afterwards.

## Baseline vs protected demo
```bash
python scripts/demo_injection.py                                  # both pipelines, 3 attacks
python scripts/demo_injection.py --off filtering --off separation # ablation: switch defenses off
streamlit run app/streamlit_app.py    # choose "Compare side by side" in the sidebar
```

## Injection detector
```bash
python scripts/scan_kb.py                 # scan the whole knowledge base, list flagged chunks
python scripts/scan_kb.py --threshold 0.6 # stricter threshold
```
Flagged chunks in the clean knowledge base are candidate false positives: read them.

## Colab (optional)
Only for heavy experiments later. Open `notebooks/00_colab_bootstrap.ipynb` in Colab.

## Rules
- Never commit API keys, tokens or datasets. Use Colab Secrets for tokens.
- Attack content is only used in controlled, sandboxed test cases.
