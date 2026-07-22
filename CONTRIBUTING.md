# Contributing

Thank you for improving this project.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Before opening a pull request, run:

```bash
ruff check src tests
pytest -q
```

Keep generated data, downloaded PDFs, secrets, model caches, and database volumes out of commits. Add tests for changes to extraction, chunking, retrieval metrics, reranking, or report generation.

When changing index parameters, report the corpus size, hardware, query count, repetitions, latency distribution, ANN recall, and answer accuracy so results remain interpretable.
