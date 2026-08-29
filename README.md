# 🇵🇪 RAG Peruvian Data Rights Assistant

A Retrieval-Augmented Generation (RAG) system designed to provide precise, verifiable, and strictly grounded legal answers regarding the **Peruvian Personal Data Protection Law (Ley N.° 29733)** and its Regulation (D.S. 003-2013-JUS).

This project was built as part of the **LLM Zoomcamp (DataTalksClub)** and meets all evaluation criteria required for certification.

---

## 🚀 Problem Description

Navigating privacy regulations in Peru can be complex. Compliance officers, software engineers, and citizens often struggle to find specific articles or understand requirements (such as ARCO rights, security measures, or registration of personal data banks).

General-purpose chatbots often produce legal hallucinations or mix regulations from other jurisdictions (like GDPR).

This project solves that problem by:
- **Zero Hallucinations Policy:** Grounding responses strictly in the official text of Law N.° 29733 and its Regulation.
- **Traceable Answers:** Automatically generating formal legal citations (e.g., `(Ley N.° 29733, Art. 14, Pág. 5)`).
- **Hybrid Search Engine:** Combining lexical search (BM25) and dense vector search with Reciprocal Rank Fusion (RRF).
- **Production-Ready Stack:** Built with `uv` for environment management, PostgreSQL for conversation logs, and Gemini 2.5 Flash as the core LLM.

**Key Value Proposition:**
- Reliable legal advice bounded strictly by provided context.
- Full transparency through retrieved passage verification.
- Completely reproducible and containerized using Docker Compose.

---

## 📂 Project Structure

```
rag-peruvian-pdp-assistant/
│── Dockerfile              # App containerization (uv-based)
│── docker-compose.yml      # Orchestrates Streamlit app & PostgreSQL
│── pyproject.toml          # Project dependencies and configuration
│── uv.lock                 # Deterministic dependency lockfile
│── README.md               # Project documentation
│
├── data/
│   ├── input/                # Original Ley N.° 29733 & Regulation PDF/JSON
│   └── output/             # Preprocessed JSONs, chunked data & SQLite vector DB
│
├── embed/
│   └── embedder.py         # Embedding generation wrapper
│
├── grafana/               # Grafana provisioning & dashboard configurations
│   ├── dashboards/        # Automated JSON dashboard definitions
│   └── provisioning/      # Datasource and provider provisioning YAMLs
│
├── src/
│   ├── app.py              # Streamlit Web Interface
│   ├── assistant.py        # Assistant initialization & entrypoint
│   ├── db.py               # PostgreSQL connection & schema setup
│   ├── db_prep.py          # Database initialization script
│   ├── ingest.py           # Automated document processing & index builder
│   └── rag.py              # Core RAG logic, Hybrid Search (RRF), Cost & Evaluation
│
└── notebooks/              # R&D, evaluation benchmarks, and experiments
```

---

## 🔎 Retrieval Flow

1. **User Query** → Passed directly from Streamlit UI or CLI.
2. **Hybrid Retrieval**:
   - **BM25 Search** via `MinSearch` for exact legal keyword matching.
   - **Dense Vector Search** via `SQLiteSearch` using embedding vectors.
3. **Reciprocal Rank Fusion (RRF)** → Combines and re-ranks top results from both engines without score normalization issues.
4. **Context Construction** → Formats retrieved chunks preserving page numbers and document types (Law or Rule).
5. **LLM Generation** → `gemini-2.5-flash` receives a strict prompt requiring inline legal citations and zero external knowledge.
6. **LLM Evaluation (In-line/Offline)** → Evaluates relevance (`RELEVANT`, `PARTLY_RELEVANT`, `NON_RELEVANT`) and tracks token costs.

### Architecture Diagram

```
            User Query
                ↓
            Streamlit UI
                ↓
    Hybrid Search (BM25 + Vector) 
                ↓
            RRF Ranker
                ↓
        Context Builder 
                ↓
    Gemini 2.5 Flash (via OpenAI API) 
                ↓
Grounded Answer + Legal Citation → User
```

---

## 📊 Evaluation

We evaluated multiple retrieval strategies and prompt configurations using a custom Golden Dataset built from actual legal queries.

### Retrieval Evaluation

| Method                 | Hit Rate @ 5 | MRR @ 5  | Selected |
|------------------------|--------------|----------|----------|
| Vector Search Only     | 0.64         | 0.45     |          |
| Text Search (BM25)     | 0.59         | 0.48     |          |
| **Hybrid Search (RRF K=1)**| **0.77**     | **0.60** | ✅       |

---

## 💻 Interface

The application provides a clean **Streamlit Web Interface**:
- Ask questions in natural Spanish regarding data privacy laws.
- View structured answers formatted in Markdown.
- Inspect exact document sources, pages, and token consumption metrics.

---

## ⚙️ Ingestion Pipeline

The automated pipeline (`src/ingest.py`) performs the following steps:
1. Loads and preprocesses legal text documents.
2. Applies a **`RecursiveCharacterTextSplitter`** (Chunk Size: 1500, Overlap: 500) respecting legal boundaries (`\n\nArtículo `, `\n\nCAPÍTULO `).
3. Generates vector embeddings for all chunks.
4. Indexes documents into SQLite Vector DB and MinSearch text index.

To run ingestion manually:
```bash
uv run python src/ingest.py
```

---

## 📈 Monitoring & Logging

All interactions are logged into a **PostgreSQL** database:
- User queries and generated answers.
- Latency (response time in seconds).
- Token usage (`prompt_tokens`, `completion_tokens`).
- Estimated LLM execution cost in USD.
- User relevance feedback.

An automated **Grafana** instance is integrated into the docker-compose setup. It auto-provisions a pre-configured dashboard reading directly from PostgreSQL with 5 core visualizations:

1. Query Volume by LLM Model (Time Series): Monitors daily traffic and distribution of models used.

2. Response Latency (Stat - Avg & P95): Tracks average and 95th percentile response times to monitor retrieval and LLM delays.

3. OpenAI Cost & Token Consumption (Stat / Bar Chart): Displays total cost in USD alongside prompt and completion token counts.

4. Retrieved Context Relevance (Pie Chart): Visualizes retrieval accuracy categories (RELEVANT, PARTLY_RELEVANT, NON_RELEVANT).

5. User Feedback Score (Stat): Aggregates total positive vs. negative user votes from the Streamlit UI.

Access Grafana at **`http://localhost:3000`** (Credentials: admin / admin).

### Operational Dashboard Overview

![Grafana Monitoring Dashboard](/dashboard.png)  
*Figure 1: Real-time Grafana dashboard tracking system performance, LLM metrics, and user feedback.*

---

## 📦 Containerization & Reproducibility

The system is fully containerized using Docker and Docker Compose.

### Prerequisites
- Docker & Docker Compose installed.
- A valid `GEMINI_API_KEY`.

### Quick Start with Docker Compose

1. **Clone the repository:**
   ```bash
   git clone https://github.com/jarl24-dev/Peruvian-Data-Rights-Assistant.git
   cd Peruvian-Data-Rights-Assistant
   ```

2. **Create a `.env` file:**
   ```env
   GEMINI_API_KEY="your_gemini_api_key_here"
   ```

3. **Build and start the services:**
   ```bash
   docker compose up --build -d
   ```

4. **Access the Web Services:**

   - Streamlit Web App: **`http://localhost:8501`**

   - Grafana Monitoring Dashboard: **`http://localhost:3000`**

---

## 🏆 Evaluation Criteria Coverage

✅ **Problem description** – Solves legal QA for Ley N.° 29733.  
✅ **Retrieval flow** – Hybrid search (BM25 + Dense) with Reciprocal Rank Fusion and LLM used in the flow.  
✅ **Retrieval evaluation** – Evaluated Hit Rate & MRR for Vector, Text, and Hybrid with differend k values.  
✅ **LLM evaluation** – Strict zero-hallucination prompt evaluated with LLM-as-a-judge.  
✅ **Interface** – Streamlit Web UI.  
✅ **Ingestion pipeline** – Automated ingestion via `src/ingest.py`.  
✅ **Monitoring** – SQL logging (PostgreSQL) and an auto-provisioned Grafana dashboard with 5 charts monitoring latency, tokens, cost, relevance, and feedback from users.  
✅ **Containerization** – Multi-container setup with Docker & Docker Compose.  
✅ **Reproducibility** – Managed via `uv` (`pyproject.toml` & `uv.lock`) and Docker Container.

---

## 📜 License

MIT License.

---

## 🙌 Acknowledgments

- [DataTalksClub](https://datatalks.club) for organizing the LLM Zoomcamp.  
- Special thanks to Alexey Grigorev and the DataTalks.Club team for their mentorship and support throughout the course.