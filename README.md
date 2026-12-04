 HEAD
#  Codebase RAG — AI Software Engineer

An AI-powered **Codebase Question Answering System** that allows developers to ask natural-language questions about an entire software repository.

Instead of manually searching through hundreds of files, developers can ask questions such as:

> **"Where is authentication implemented?"**

> **"How does the rate limiter work?"**

> **"Which files handle database connections?"**

> **"Explain the request flow from the API endpoint to the database."**

The system retrieves the most relevant parts of the codebase and uses an LLM to generate a context-aware answer.

---

##  Why Codebase RAG?

Large software repositories are difficult to understand because important information is distributed across:

* Multiple files
* Classes and functions
* Configuration files
* Dependencies
* Documentation
* Different modules

Traditional keyword search is often insufficient because a developer may not know the exact function or file name they are looking for.

**Codebase RAG combines code ingestion, embeddings, vector search, and LLM-based generation to create an AI assistant that understands a repository.**

---

##  Features

###  Repository Ingestion

Load and analyze a complete local or GitHub repository.

The ingestion pipeline:

```text
Repository
    ↓
File Discovery
    ↓
File Filtering
    ↓
Code Parsing
    ↓
Code Chunking
    ↓
Embedding Generation
    ↓
Vector Store
```

---

###  Code-Aware Processing

Instead of treating source code as ordinary text, the system is designed around code-specific structures such as:

* Files
* Classes
* Functions
* Methods
* Imports
* Modules

This allows retrieval to return meaningful pieces of the codebase.

---

###  Semantic Retrieval

User questions are converted into embeddings and compared against indexed code chunks.

For example:

```text
User Query
    ↓
"What handles authentication?"
    ↓
Query Embedding
    ↓
Vector Similarity Search
    ↓
Relevant Code Chunks
```

This makes it possible to find relevant code even when the user's wording does not exactly match the source code.

---

###  LLM-Powered Answers

Retrieved code is supplied to the language model as context.

The LLM then generates an explanation based on the retrieved repository information.

```text
Question
    ↓
Retriever
    ↓
Relevant Code
    ↓
LLM
    ↓
Context-Aware Answer
```

---

###  Interactive UI

The project includes a Streamlit-based interface where developers can interact with the Codebase RAG system.

---

##  System Architecture

```text
                    ┌─────────────────────┐
                    │    GitHub / Local   │
                    │     Repository      │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Repository Ingestion│
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │   File Filtering    │
                    │   & Code Parsing    │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │    Code Chunking     │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Embedding Generation│
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │    Vector Store     │
                    │      Qdrant         │
                    └──────────┬──────────┘
                               │
                     User Question
                               │
                               ▼
                    ┌─────────────────────┐
                    │  Query Embedding    │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │  Semantic Retrieval │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │        LLM          │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Answer + References │
                    └─────────────────────┘
```

---

##  Project Structure

```text
CodeBase_RAG/
│
├── backend/
│   └── API/backend services
│
├── embeddings/
│   └── Embedding generation
│
├── ingestion/
│   ├── Repository loading
│   ├── File scanning
│   ├── File filtering
│   └── Code processing
│
├── llm/
│   └── LLM interaction and generation
│
├── retrieval/
│   └── Semantic retrieval logic
│
├── vector_store/
│   └── Vector database operations
│
├── ui/
│   └── Streamlit interface
│
├── tests/
│   └── Test cases
│
├── requirements.txt
├── pyproject.toml
├── .gitignore
└── README.md
```

---

##  Tech Stack

| Technology      | Purpose                        |
| --------------- | ------------------------------ |
| **Python**      | Core programming language      |
| **FastAPI**     | Backend/API layer              |
| **Streamlit**   | Interactive frontend           |
| **Qdrant**      | Vector database                |
| **Tree-sitter** | Code parsing                   |
| **NetworkX**    | Dependency/relationship graph  |
| **OpenAI**      | LLM capabilities               |
| **RAG**         | Retrieval-Augmented Generation |

The repository currently defines Python `>=3.11` in `pyproject.toml`.

### Google sign-in

CodeLens uses Streamlit's built-in OpenID Connect support for Google sign-in. Copy
`.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`, create a Google OAuth
web client, and set the registered redirect URI to the same `redirect_uri` value
(for local development: `http://localhost:8501/oauth2callback`). Keep the real
secrets file private. Google accounts and their project/QA history are stored in
`data/accounts.sqlite3` by default; set `CODELENS_AUTH_DB` to change its location.
Qdrant collections created by each account are prefixed with that account's
opaque ID. Demo and guest access remain available.

### AI code refactoring

Open **Refactor** to choose a Python file from an indexed repository, inspect
function complexity and identical function bodies, and request an AI proposal
with the configured Gemini or Groq model. CodeLens displays the explanation,
before/after source, and unified diff. Nothing is written until you approve that
specific preview and select **Apply approved refactor**; applying also rejects
files that changed after analysis. Review and run the repository's regression
tests after applying a proposal.

### API Explorer

Open **API Explorer** for statically detected FastAPI and Flask routes plus
common Express route patterns. It lists HTTP methods, parameters, Pydantic request
and response models, detected authentication dependencies, source locations, and
links to referenced schemas or dependency functions. Results come from source
analysis rather than generated guesses; dynamically constructed routes and
runtime-only behavior may not be detectable.

### AI repository onboarding

Open **Onboard** with an indexed repository to get a cited overview, folder
structure, entry points, execution flow, and setup guide. Follow-up questions
use hybrid RAG retrieval and return file/line citations. Guides are stored in
the signed-in account history and reused while the indexed source fingerprint
matches; if relevant files change after indexing, CodeLens asks you to reindex
before generating a refreshed guide.

### Repository comparison

Open **Compare** to compare any two resolvable branches, tags, or commits in an
indexed local Git checkout. CodeLens reads the Git trees without switching the
working tree and inspects changed blobs only, with configurable file-count and
blob-size limits. It reports added, removed, and modified files, Python
functions/classes and API routes, import-graph changes, declared dependencies,
and configuration key changes. Configuration values are not displayed. GitPython
must be installed as specified by the project requirements; comparisons are
limited to references already present in the local checkout.

### AI debugging assistant

Open **Debug** with a repository mounted, paste a stack trace, error, or failing
test, and optionally add reproduction context. The assistant prioritizes exact
traceback paths and symbol matches, then uses hybrid RAG retrieval for additional
evidence. It reports cited probable causes, alternatives, model-estimated
confidence, and source-grounded unified diff previews. Debug patches are preview
only and are never written to repository files.

### Repository search

Open **Search** with a repository mounted to search by hybrid semantic/keyword
ranking, semantic similarity, keywords, or exact function/class symbol. Filters
cover file extension, directory prefix, language, symbol, and exact file path.
Results include ranked snippets with file and line references. Reindexing uses
stable chunk IDs and content/metadata fingerprints to skip embeddings for
unchanged chunks and remove stale chunks for the same indexed repository.

### Repository code quality

Open **Quality** and scan an indexed repository to view Python file counts,
lines, cyclomatic complexity, identical function bodies, parse errors, and
file-level metrics. A root `coverage.xml` and an installed Ruff executable are
used when available; missing reports or tools are shown as unavailable rather
than estimated. The maintainability proxy and technical-debt minutes are
heuristics, not measured quality or remediation time. Save snapshots to track
measured complexity/duplication and estimated maintainability trends per
repository.

### Repository health monitoring

Open **Health** and run a repository scan to save an account-scoped health
report. It compares dependency manifests against the previous report, checks
the saved index fingerprint, reads available JUnit test reports, measures
source quality, and shows suggestions and historical summaries. Registry-backed
outdated-package and advisory checks are opt-in and use installed `npm` and
`pip-audit` tools; they may contact package registries. Running pytest is a
separate opt-in because it executes the repository's tests. No scheduled jobs
or continuous LLM calls are used. Quality trends use snapshots saved from the
Repository Quality page.

### Engineering report export

Open **Reports**, select a repository and report sections, then build a preview
to download Markdown or PDF. Reports combine existing onboarding, comparison,
health, quality, API, debugging, refactoring, and saved Q&A results when
available; they do not rerun analyses or request new LLM output. Each report
includes a UTC generation timestamp, current local Git commit when available,
and source paths or line references carried by the original analyses. Missing
analysis sections are identified in the report.

### Subscription usage and plans

**Usage & Plans** displays Free, Pro, and Team limits, account-level AI request
and token usage, indexed repository count, and indexed source bytes. LLM usage
is metered from provider token metadata where available and otherwise recorded
as an estimate. Quotas are reserved transactionally before each AI call and
repository indexing, so simultaneous requests cannot bypass the configured
limits. Advanced AI workflows require Pro or Team; existing guests remain on
Free. The REST API uses a shared `api` service account because its current
endpoints do not authenticate individual callers.

No payment processor is included. Deployments can configure
`CODELENS_BILLING_ADAPTER=module.path:factory` with a real provider adapter
implementing `create_checkout_url(user_id=..., plan=...)`; verified provider
events can apply plan changes through the `set_account_plan` hook.

---

##  Example Questions

Once a repository has been indexed, you can ask questions such as:

### Architecture

```text
How is this project structured?
```

### Authentication

```text
Where is authentication implemented?
```

### Database

```text
How does the application connect to the database?
```

### API Flow

```text
Explain what happens when a request reaches the API.
```

### Specific Function

```text
What does the RepositoryScanner class do?
```

### Dependencies

```text
Which modules depend on the retrieval system?
```

### Debugging

```text
Where could this error originate from?
```

---

##  RAG Pipeline

The application follows a Retrieval-Augmented Generation workflow.

### Step 1 — Repository Ingestion

The repository is scanned recursively to identify relevant source files.

Unnecessary files such as generated files, caches, and other ignored content can be excluded.

### Step 2 — Code Processing

Source files are processed and divided into meaningful chunks.

### Step 3 — Embedding Generation

Each chunk is converted into a numerical vector representation.

### Step 4 — Vector Storage

Embeddings and associated metadata are stored in the vector database.

### Step 5 — Query Processing

When a developer asks a question, the query is converted into an embedding.

### Step 6 — Retrieval

The system searches for code chunks that are semantically similar to the query.

### Step 7 — Context Construction

The retrieved code is assembled into context for the language model.

### Step 8 — Answer Generation

The LLM generates a response using the retrieved repository context.

---

##  Key Concepts Demonstrated

This project demonstrates practical implementation of:

* Retrieval-Augmented Generation (RAG)
* Semantic search
* Vector databases
* Embeddings
* LLM application development
* Code parsing
* Repository indexing
* Information retrieval
* Backend API development
* Dependency graphs
* AI-assisted software engineering

---

##  Use Cases

###  Developers

Quickly understand unfamiliar codebases.

###  Software Engineers

Reduce the time required to navigate large repositories.

###  Students

Learn how real-world software projects are structured.

###  Code Review

Find relevant implementations and dependencies.

###  Debugging

Locate potentially relevant components for a reported issue.


---

##  Current Status

 **Under active development**

The current implementation focuses on building the core Codebase RAG pipeline, including repository ingestion, code processing, retrieval, vector storage, LLM integration, and the Streamlit interface.

---

##  Why This Project?

Codebase RAG explores how **RAG systems can move beyond document question-answering and become useful developer tools**.

The goal is to build an AI Software Engineer capable of understanding the structure and implementation of a real software repository and helping developers navigate it efficiently.

---

# CodeLens
CodeLens is an AI-powered codebase assistant that helps developers understand, explore, and interact with code repositories. It uses code ingestion, semantic embeddings, and Qdrant vector search to retrieve relevant code context, then leverages LLMs such as Google Gemini to generate intelligent answers. 
 07ac403185a209a693d26c4f71d8a9caf03ebf03
