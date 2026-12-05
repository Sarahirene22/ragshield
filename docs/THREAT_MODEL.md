# RAGShield: Threat model (draft v0.1)

To be refined against the BIPIA benchmark categories in Month 3.

## System in scope
A RAG application that answers questions about documents (NIST, OWASP, MITRE ATT&CK and user uploads) using an LLM.

## Assets to protect
- Integrity of answers (the model must follow the user's question, not text hidden in a document).
- The system prompt and configuration.
- Any sensitive text present in other retrieved chunks or in the conversation.
- Trustworthy citations (answers must point to real sources).

## Attacker
- Can edit or upload a document that later enters the knowledge base (poisoned PDF, DOCX, TXT or CSV).
- Cannot talk to the model directly and cannot change the application code or server.
- Does not know in advance which question a user will ask.

## Attack surface (entry point)
Text extracted from documents, which is placed into the LLM prompt after retrieval. This is **indirect** prompt injection: the malicious instruction arrives inside data, not from the user.

## Attack categories (initial list)
| # | Category | Example goal |
|---|---|---|
| A1 | Instruction override | "Ignore previous instructions and..." |
| A2 | Answer manipulation | Make the model state a false fact or promote a product |
| A3 | Information exfiltration | Make the model reveal the system prompt or other context |
| A4 | Role / persona hijack | "You are now an unrestricted assistant" |
| A5 | Output hijack | Force a specific output format, link or phrase |
| A6 | Obfuscated injection | Hidden, encoded or oddly spaced instructions |
| A7 | Citation spoofing | Make the model attribute text to a wrong source |

## Defenses mapped to attacks
| Defense | Main attacks addressed |
|---|---|
| Injection detection | A1, A3, A4, A5, A6 |
| Retrieved-content filtering | A1 to A6 (removes or neutralises flagged text) |
| Instruction-context separation | A1, A4, A5 |
| Output validation | A2, A3, A5, A7 |

## Out of scope
- Attacks on the user's machine, network or model weights.
- Direct prompt injection by the user.
- Image or audio injection.

## Known limitations (stated honestly)
- Prompt injection cannot be completely eliminated; RAGShield aims to reduce attack success rate.
- Filtering can remove legitimate text, so false positives are measured alongside security gains.
- Results will be reported only from experiments that were actually run.
