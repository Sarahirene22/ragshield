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

## Colab setup
Open `notebooks/00_colab_bootstrap.ipynb` in Colab and run the cells top to bottom.

## Rules
- Never commit API keys, tokens or datasets. Use Colab Secrets for tokens.
- Attack content is only used in controlled, sandboxed test cases.
