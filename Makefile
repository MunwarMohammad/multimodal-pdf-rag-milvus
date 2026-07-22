.PHONY: install services extract chunk indexes evaluate ask test lint clean-services

install:
	python -m pip install -e ".[dev]"

services:
	docker compose up -d

extract:
	pdf-rag extract --pdf-dir data/pdfs --output work/pages.jsonl --min-pages 200

chunk:
	pdf-rag chunk --pages work/pages.jsonl --output work/chunks-v2.jsonl

indexes:
	pdf-rag build-indexes --chunks-path work/chunks-v2.jsonl

evaluate:
	pdf-rag evaluate --queries data/evaluation_queries.json --output outputs/benchmark.json --top-k 5 --repetitions 100

ask:
	pdf-rag ask "What did private investment in generative AI reach in 2024?" --index ivf --candidates 20 --top-k 5 --output outputs/multimodal-pdf-rag-report.docx

test:
	pytest -q

lint:
	ruff check src tests

clean-services:
	docker compose down
