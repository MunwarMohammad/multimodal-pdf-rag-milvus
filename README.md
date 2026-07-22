# Multimodal PDF RAG with Milvus

A reproducible document-intelligence pipeline that extracts text, tables, and images from large PDF collections, performs semantic chunking and dense embedding, benchmarks three Milvus vector indexes, reranks results with BM25, generates a grounded answer with an LLM, and exports the result to DOCX.

## Verified demonstration

The reference run used two public reports:

- [Stanford 2025 AI Index Report](https://hai.stanford.edu/assets/files/hai_ai_index_report_2025.pdf)
- [NIST AI Risk Management Framework 1.0](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf)

The PDFs are not committed to this repository. Download them from their official sources and place them in `data/pdfs/`.

| Measurement | Result |
|---|---:|
| Documents | 2 |
| Pages | 505 |
| Detected tables | 722 |
| Extracted images | 254 |
| Semantic chunks | 1,922 |
| Embedding model | `BAAI/bge-small-en-v1.5` |

### Index benchmark

Each index was tested with nine labeled questions and 100 timed searches per question.

| Index | Mean latency | P95 latency | ANN Recall@5 | Answer accuracy@5 | MRR |
|---|---:|---:|---:|---:|---:|
| FLAT | 0.891 ms | 1.354 ms | 100% | 100% | 0.889 |
| HNSW | 0.788 ms | 1.123 ms | 100% | 100% | 0.889 |
| **IVF_FLAT** | **0.746 ms** | **0.995 ms** | **100%** | **100%** | **0.889** |

These measurements describe this small 1,922-vector corpus and local hardware. Benchmark your own deployment instead of assuming IVF_FLAT will always be fastest.

## Architecture

```mermaid
flowchart LR
    A[Multiple PDFs] --> B[Text extraction]
    A --> C[Table extraction]
    A --> D[Image extraction and OCR]
    B --> E[Page records]
    C --> E
    D --> E
    E --> F[Semantic chunking]
    F --> G[BGE embeddings]
    G --> H1[Milvus FLAT]
    G --> H2[Milvus HNSW]
    G --> H3[Milvus IVF_FLAT]
    H1 --> I[Retriever benchmark]
    H2 --> I
    H3 --> I
    I --> J[Vector and BM25 reranking]
    J --> K[Grounded prompt]
    K --> L[OpenAI or local FLAN-T5]
    L --> M[DOCX report]
```

## Features

- Validates that the corpus contains multiple PDFs totaling at least 200 pages.
- Extracts PDF text with PyMuPDF, tables with pdfplumber, and embedded images with nearby figure context.
- Uses Tesseract OCR automatically when the executable is available.
- Splits documents at semantic topic changes while enforcing an 1,800-character ceiling.
- Builds physically separate FLAT, HNSW, and IVF_FLAT Milvus collections.
- Reports mean and p95 latency, exact ANN Recall@k, answer Hit@k, MRR, and every cosine score.
- Uses a normalized hybrid of vector similarity and BM25 for reranking.
- Supports OpenAI generation when `OPENAI_API_KEY` is configured.
- Falls back to local `google/flan-t5-small` generation with evidence-level majority voting.
- Produces a styled Word report containing corpus statistics, index results, the generated answer, citations, and retrieved evidence.

## Requirements

- Python 3.11+
- Docker Desktop or another Docker-compatible runtime
- At least two PDFs totaling 200 pages
- Optional: Tesseract OCR
- Optional: LibreOffice for visual DOCX verification

Milvus Lite cannot be used for this benchmark because it supports only FLAT. The included Docker Compose file starts full standalone Milvus.

## Quick start

```bash
git clone https://github.com/YOUR-USERNAME/multimodal-pdf-rag-milvus.git
cd multimodal-pdf-rag-milvus

python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env

docker compose up -d
```

Download the two reference PDFs or provide your own corpus:

```text
data/pdfs/
├── nist-ai-rmf-1.0.pdf
└── stanford-ai-index-2025.pdf
```

Run the pipeline:

```bash
pdf-rag extract --pdf-dir data/pdfs --output work/pages.jsonl --min-pages 200
pdf-rag chunk --pages work/pages.jsonl --output work/chunks-v2.jsonl
pdf-rag build-indexes --chunks-path work/chunks-v2.jsonl
pdf-rag evaluate --queries data/evaluation_queries.json \
  --output outputs/benchmark.json --top-k 5 --repetitions 100
pdf-rag ask "What did private investment in generative AI reach in 2024?" \
  --index ivf --candidates 20 --top-k 5 \
  --output outputs/multimodal-pdf-rag-report.docx
```

Equivalent convenience commands are available through `make`.

## Accuracy definitions

- **Cosine score:** similarity between a query and one returned vector; it is not an accuracy measurement.
- **ANN Recall@k:** overlap between an approximate index and the exact FLAT top-k neighbors.
- **Answer accuracy@k:** proportion of evaluation questions whose top-k results contain the labeled answer terms.
- **MRR:** mean reciprocal rank of the first answer-bearing result.

Evaluation labels are stored in `data/evaluation_queries.json`. Replace or expand them when using a different corpus.

## Repository layout

```text
.
├── .github/workflows/ci.yml
├── data/
│   ├── README.md
│   ├── evaluation_queries.json
│   └── pdfs/.gitkeep
├── docs/architecture.md
├── examples/
│   ├── benchmark-summary.csv
│   ├── multimodal-pdf-rag-report.docx
│   └── run-manifest.json
├── src/pdf_rag/
│   ├── cli.py
│   └── core.py
├── tests/test_core.py
├── .env.example
├── .gitignore
├── docker-compose.yml
├── LICENSE
├── Makefile
└── pyproject.toml
```

## Security and data policy

- Never commit `.env`, API keys, local model caches, or Milvus volumes.
- Confirm redistribution rights before committing third-party PDFs.
- Treat extracted text and generated reports as potentially sensitive when using private documents.

## License

Released under the MIT License. Source PDFs retain their original terms and are not covered by this repository's license.
