# 🤖 Persona-Adaptive Customer Support Agent

A production-ready AI support chatbot that **detects your customer's communication style** and adapts its response tone, depth, and format automatically — powered by **Google Gemini** and **ChromaDB**.

---

## 📋 Table of Contents

- [What It Does](#what-it-does)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [File Reference](#file-reference)
- [Setup & Installation](#setup--installation)
- [Running the App](#running-the-app)
- [How to Use the UI](#how-to-use-the-ui)
- [Adding Your Own Knowledge Base](#adding-your-own-knowledge-base)
- [Configuration Reference](#configuration-reference)
- [Persona Behaviours](#persona-behaviours)
- [Escalation System](#escalation-system)
- [Test Scenarios](#test-scenarios)
- [Troubleshooting](#troubleshooting)

---

## What It Does

Every customer communicates differently. This agent:

1. **Reads** the incoming message and **classifies** the customer into one of three personas using Gemini
2. **Searches** a local vector database of your support documents using semantic similarity
3. **Generates** a response tailored to the detected persona — technical depth for engineers, empathy for frustrated users, brevity for executives
4. **Escalates** automatically to a human agent when confidence is low, topics are sensitive, or frustration persists

---

## Architecture

```
[User Message]
      │
      ▼
[Persona Classifier]  ──────────────────────────────────────────────┐
  (Gemini + JSON)                                                    │
      │                                                              │
      │  persona tag                                                 │
      ▼                                                              │
[RAG Pipeline]                                                       │
  │                                                                  │
  ├─ Embed query (gemini-embedding-001)                              │
  └─ ChromaDB cosine search → Top-3 chunks                          │
      │                                                              │
      ▼                                                              ▼
[Escalation Check] ──── triggers? ────► [Handoff JSON Generator]
      │                                        │
      │ no escalation                          │ escalated
      ▼                                        ▼
[Adaptive Prompt Engine]            [Human Agent Ticket]
  (persona instructions
   + RAG context injected)
      │
      ▼
[Gemini Response]
      │
      ▼
[Streamlit Chat UI]
```

---

## Project Structure

```
persona-support-agent/
│
├── data/                            # Your knowledge base documents
│   ├── api_troubleshooting.md       # API errors, auth, rate limits, webhooks
│   ├── billing_policy.txt           # Plans, refunds, cancellations, disputes
│   └── password_reset_guide.txt     # Login, MFA, SSO, session management
│
├── src/
│   ├── __init__.py                  # Package marker
│   ├── config.py                    # All settings in one place
│   ├── classifier.py                # Persona detection via Gemini
│   ├── rag_pipeline.py              # Document ingestion + ChromaDB retrieval
│   ├── generator.py                 # Prompt builder + LLM response caller
│   └── escalator.py                 # Escalation logic + handoff JSON
│
├── app.py                           # Streamlit web UI (entry point)
├── requirements.txt                 # pip dependencies
├── .env.example                     # API key template
└── README.md                        # This file
```

---

## File Reference

### `app.py` — Streamlit Web UI
The main entry point. Renders the chat interface, sidebar controls, session statistics, and wires all backend modules together per message turn.

**Key responsibilities:**
- Loads and caches the RAG pipeline on first run
- Displays persona badge, classification details, and retrieved context per response
- Shows the human-agent handoff ticket when escalation is triggered
- Tracks session stats: total queries, escalation count, persona distribution
- Provides quick-test buttons in the sidebar for all three personas

---

### `src/config.py` — Central Configuration
Single source of truth for every tunable setting. Edit this file to change model names, thresholds, paths, or chunk sizes without touching any other file.

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | *(from .env)* | Your Google Gemini API key |
| `GENERATION_MODEL` | `gemini-2.5-flash` | Model used for response generation and classification |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Model used for document and query embedding |
| `CHROMA_DB_DIR` | `./chroma_db` | Local folder where ChromaDB persists the vector index |
| `COLLECTION_NAME` | `support_kb` | Name of the ChromaDB collection |
| `CHUNK_SIZE` | `500` | Characters per document chunk |
| `CHUNK_OVERLAP` | `50` | Characters of overlap between adjacent chunks |
| `TOP_K_RESULTS` | `3` | Number of chunks retrieved per query |
| `CONFIDENCE_THRESHOLD` | `0.45` | Minimum cosine similarity score before escalation |
| `FRUSTRATION_TURN_LIMIT` | `3` | Consecutive frustrated turns before escalation |
| `SENSITIVE_KEYWORDS` | *(list)* | Keywords that trigger immediate escalation |
| `DATA_DIR` | `./data` | Folder scanned for knowledge base documents |
| `SUPPORTED_EXTENSIONS` | `.txt .md .pdf` | File types ingested into the vector DB |

---

### `src/classifier.py` — Persona Classifier
Sends the user's message to Gemini with a strict structured JSON schema and returns the detected persona, confidence score, and reasoning.

**Output schema:**
```json
{
  "persona": "Technical Expert | Frustrated User | Business Executive",
  "confidence": 0.0 - 1.0,
  "reasoning": "Brief explanation of why this persona was chosen"
}
```

**Main function:**
```python
classify_customer_persona(user_message: str) -> dict
```

---

### `src/rag_pipeline.py` — RAG Pipeline
Handles the full document lifecycle: reading files from disk, chunking text, generating embeddings, persisting in ChromaDB, and executing semantic search at query time.

**Key methods:**

| Method | Description |
|---|---|
| `ingest_all_documents(data_dir)` | Scans `data/` and ingests all supported files. Idempotent — skips already-indexed chunks |
| `ingest_document(doc_name, content)` | Chunks and embeds a single document string |
| `get_embedding(text)` | Calls `gemini-embedding-001` and returns a `list[float]` |
| `retrieve_context(query, top_k)` | Embeds the query and returns top-k matching chunks with scores |
| `is_empty()` | Returns `True` if no documents have been indexed yet |

**Retrieved chunk format:**
```python
{
  "text": "...chunk content...",
  "source": "api_troubleshooting.md",
  "score": 0.87   # cosine similarity, 0-1 (higher = more relevant)
}
```

**Embedding notes:**
- Uses `gemini-embedding-001` (the correct model name for `google-genai` SDK v1+)
- ChromaDB is configured with `hnsw:space: cosine` for cosine distance
- Distance is converted to similarity via `score = 1 - distance / 2`

---

### `src/generator.py` — Adaptive Response Generator
Combines the classified persona, retrieved context chunks, and user query into a persona-specific system prompt, then calls Gemini to produce the final response.

**Main function:**
```python
generate_adaptive_response(
    user_query: str,
    persona: str,
    context_chunks: list[dict],
    conversation_history: list[dict] | None,
    frustrated_turn_count: int
) -> dict
```

**Return value:**
```python
{
  "escalated": False,
  "escalation_reason": "",        # empty string when not escalated
  "response": "...",              # the generated reply
  "handoff_json": None            # populated only when escalated
}
```

Includes an **exponential backoff retry wrapper** for API rate-limit resilience (up to 5 retries with jitter).

---

### `src/escalator.py` — Escalation Engine
Evaluates three independent conditions before every response and, when triggered, generates a structured handoff ticket for the human agent team.

**Trigger functions:**

| Function | Trigger condition |
|---|---|
| `_low_confidence(chunks)` | Best chunk similarity score < `CONFIDENCE_THRESHOLD` (0.45) |
| `_is_sensitive_topic(query)` | Query contains any keyword from `SENSITIVE_KEYWORDS` |
| `_repeated_frustration(count)` | Frustrated turn count ≥ `FRUSTRATION_TURN_LIMIT` (3) |

**Handoff JSON structure:**
```json
{
  "ticket_metadata": {
    "created_at": "2025-01-01T12:00:00+00:00",
    "escalation_reason": "sensitive_topic_detected",
    "customer_persona": "Frustrated User"
  },
  "issue_summary": {
    "detected_issue": "First 250 chars of the user query...",
    "retrieval_confidence": 0.312,
    "sources_consulted": ["billing_policy.txt"]
  },
  "conversation_snapshot": [...last 6 turns...],
  "recommended_actions": [
    "Review the customer's full conversation history before responding.",
    "Verify account ownership and transaction records.",
    "Loop in the billing or finance team if a refund is requested."
  ]
}
```

---

### `data/` — Knowledge Base Documents

| File | Contents |
|---|---|
| `api_troubleshooting.md` | 401/403 errors, rate limiting, database timeouts, webhook setup |
| `billing_policy.txt` | Plans and pricing, refund policy, duplicate charges, cancellation steps |
| `password_reset_guide.txt` | Password reset flow, MFA setup, SSO accounts, session management, cookie clearing |

To add more documents, drop any `.txt`, `.md`, or `.pdf` file into the `data/` folder and click **Load Knowledge Base** again in the sidebar.

---

## Setup & Installation

### Prerequisites
- Python **3.11** or higher
- A **Google Gemini API key** — get one free at [aistudio.google.com](https://aistudio.google.com)

### Step 1 — Clone / unzip the project

```bash
cd persona-support-agent
```

### Step 2 — Create a virtual environment

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Configure your API key

```bash
cp .env.example .env
```

Open `.env` and replace the placeholder:

```env
GEMINI_API_KEY="your_actual_gemini_api_key_here"
```

> Alternatively, paste the key directly into the sidebar input field when the app is running.

---

## Running the App

```bash
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

On first run you **must** click **⚡ Load Knowledge Base** in the sidebar before sending any messages. This embeds all documents into ChromaDB (takes ~10–30 seconds depending on document size). Subsequent runs load the persisted index instantly.

---

## How to Use the UI

### Sidebar

| Control | Purpose |
|---|---|
| **Gemini API Key** | Paste your key here if not set in `.env` |
| **⚡ Load Knowledge Base** | Ingest and embed all `data/` documents into ChromaDB |
| **Session Stats** | Live count of total queries and escalations this session |
| **Persona Distribution** | Breakdown of detected personas across the session |
| **Quick Test Prompts** | One-click buttons to test each persona and the escalation flow |
| **🗑️ Clear Conversation** | Resets the chat and all session counters |

### Chat Area

Each assistant response shows:
- **Persona badge** — coloured tag showing the detected persona
- **Response** — the adaptive reply grounded in your documents
- **🔬 Classification Details** *(expandable)* — persona, confidence score, and reasoning
- **📚 Retrieved Context** *(expandable)* — the exact chunks pulled from your knowledge base and their similarity scores
- **📋 Human Agent Handoff Ticket** *(expandable, only when escalated)* — full structured JSON for the support team

---

## Adding Your Own Knowledge Base

1. Drop `.txt`, `.md`, or `.pdf` files into the `data/` folder
2. Delete the existing `chroma_db/` folder to force a full re-index:
   ```bash
   rm -rf chroma_db/
   ```
3. Restart the app and click **⚡ Load Knowledge Base**

**Tips for better retrieval:**
- Keep articles focused on one topic per file
- Use clear headings and numbered steps — the chunker respects paragraph boundaries
- Aim for articles of 300–2000 words; very long files are fine but very short ones may not chunk well
- PDF text extraction works best on text-based PDFs; scanned image PDFs require OCR pre-processing

---

## Configuration Reference

All settings live in `src/config.py`. The most commonly tuned values:

```python
# Raise to get longer, more detailed chunks (default 500)
CHUNK_SIZE: int = 500

# Lower this to escalate more aggressively on low-confidence queries (default 0.45)
CONFIDENCE_THRESHOLD: float = 0.45

# How many turns of frustration before forcing a human handoff (default 3)
FRUSTRATION_TURN_LIMIT: int = 3

# Add keywords that should always trigger escalation
SENSITIVE_KEYWORDS: list[str] = [
    "refund", "billing", "charge", "lawsuit", "legal", ...
]

# Return more context chunks per query (default 3)
TOP_K_RESULTS: int = 3
```

---

## Persona Behaviours

### ⚙️ Technical Expert
**Triggered by:** API jargon, error codes, config questions, code/log references

**Response style:**
- Root-cause analysis with numbered steps
- Code blocks and exact API parameters
- Technical terminology used accurately
- No hand-holding; assumes domain knowledge

**Example trigger:** *"Our production API key is returning 401 Unauthorized. Check the bearer token header format."*

---

### 😤 Frustrated User
**Triggered by:** Emotional language, exclamation marks, urgency words, expressions of dissatisfaction

**Response style:**
- Opens with genuine empathy and acknowledgement
- Simple bullet-point action steps
- No jargon; plain language throughout
- Ends with a clear "what happens next" statement

**Example trigger:** *"This is ridiculous! I've been locked out for an hour and nothing works!!!"*

---

### 💼 Business Executive
**Triggered by:** ROI, SLA, timelines, business impact, high-level outcome language

**Response style:**
- Bottom-line answer first
- Estimated resolution timeline
- Business impact summary
- Under 150 words; no technical detail

**Example trigger:** *"Our operational uptime is at risk. What is the resolution timeline for billing disputes?"*

---

## Escalation System

The agent escalates to a human when **any** of the following conditions are true:

| Condition | Threshold | Reason Code |
|---|---|---|
| Best chunk similarity score too low | < 0.45 | `low_retrieval_confidence` |
| Query contains a sensitive keyword | any match | `sensitive_topic_detected` |
| User has been frustrated consecutively | ≥ 3 turns | `repeated_frustration_N_turns` |

**Sensitive keywords (default):** `refund`, `billing`, `charge`, `lawsuit`, `legal`, `cancel account`, `account deletion`, `dispute`, `fraud`, `unauthorized charge`, `duplicate charge`

When escalated, the agent:
1. Sends a polite handoff message to the user
2. Generates a full JSON ticket with issue summary, persona, confidence score, sources consulted, conversation snapshot, and recommended next actions for the human agent

---

## Test Scenarios

Use the **Quick Test Prompts** in the sidebar or paste these directly into the chat:

| # | Message | Expected Persona | Expected Behaviour |
|---|---|---|---|
| 1 | `Where is the guide to clear cookies? It's been an hour and nothing loads!` | Frustrated User | Empathetic opener, simple bullet steps |
| 2 | `What are the header parameter requirements for bearer token auth?` | Technical Expert | Code blocks, HTTP header details |
| 3 | `Our SLA is at risk. What is the timeline to resolve billing disputes?` | Business Executive | Short, timeline-focused, no jargon |
| 4 | `I'm getting 500 errors on your database integration endpoint.` | Technical Expert | Step-by-step diagnostics, log references |
| 5 | `My billing statement has duplicate charges. I demand an immediate refund!` | Frustrated User | **Escalates** — sensitive billing keyword detected |

---

## Troubleshooting

### `404 NOT_FOUND` on embedding model
Ensure `EMBEDDING_MODEL` in `src/config.py` is exactly:
```python
EMBEDDING_MODEL: str = "gemini-embedding-001"
```
Do **not** use `text-embedding-004` or add a `models/` prefix — these are legacy names for the old SDK.

### `EmbedContentResponse has no attribute 'embedding'`
Stale bytecode cache. Run:
```bash
find . -name "*.pyc" -delete
find . -name "__pycache__" -exec rm -rf {} + 2>/dev/null
rm -rf chroma_db/
streamlit run app.py
```

### Knowledge base not finding relevant answers
- Check that `chroma_db/` was built after your documents were added
- Delete `chroma_db/` and re-click **Load Knowledge Base**
- Lower `CONFIDENCE_THRESHOLD` in `config.py` (e.g., to `0.35`) to be less strict before escalating
- Increase `TOP_K_RESULTS` to retrieve more chunks per query

### API rate limit errors
The generator includes automatic exponential backoff (up to 5 retries). If you hit sustained limits, reduce concurrent usage or upgrade your Gemini API plan.

### Streamlit shows blank page
```bash
# Confirm streamlit is installed in the active venv
pip install streamlit --break-system-packages
streamlit run app.py
```

---

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| `google-genai` | ≥ 1.0.0 | Gemini generation and embedding API |
| `streamlit` | ≥ 1.30.0 | Chat web interface |
| `chromadb` | ≥ 0.4.0 | Local persistent vector database |
| `langchain-text-splitters` | ≥ 0.0.1 | Recursive character text chunking |
| `pypdf` | ≥ 3.0.0 | PDF text extraction |
| `python-dotenv` | ≥ 1.0.0 | `.env` file loading |

---

*Built with Google Gemini · ChromaDB · Streamlit*