from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import typer
from sentence_transformers import SentenceTransformer

from .core import (
    INDEX_CONFIGS, MilvusStore, answer_question, benchmark, extract_pdfs, load_chunks,
    embed_query, load_pages, rerank_bm25, save_chunks, semantic_chunk_pages, write_report_docx,
)

app = typer.Typer(no_args_is_help=True)


def embedding_model() -> SentenceTransformer:
    return SentenceTransformer(os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"))


def store() -> MilvusStore:
    return MilvusStore(os.getenv("MILVUS_URI", "http://localhost:19530"), os.getenv("MILVUS_TOKEN", ""))


@app.command()
def extract(pdf_dir: Path = Path("data/pdfs"), output: Path = Path("work/pages.jsonl"), min_pages: int = 200, ocr: bool = True):
    records = extract_pdfs(pdf_dir, output, min_pages, ocr)
    typer.echo(
        f"Extracted {len(records)} pages, {sum(len(r.tables) for r in records)} tables, "
        f"and {sum(len(r.images) for r in records)} images into {output}"
    )


@app.command()
def chunk(pages: Path = Path("work/pages.jsonl"), output: Path = Path("work/chunks.jsonl")):
    chunks = semantic_chunk_pages(load_pages(pages), embedding_model())
    save_chunks(chunks, output)
    typer.echo(f"Created {len(chunks)} semantic chunks in {output}")


@app.command("build-indexes")
def build_indexes(chunks_path: Path = Path("work/chunks.jsonl")):
    chunks = load_chunks(chunks_path)
    model = embedding_model()
    vectors = np.asarray(model.encode([c.text for c in chunks], normalize_embeddings=True, show_progress_bar=True))
    db = store()
    for key in INDEX_CONFIGS:
        typer.echo(f"Built {db.rebuild(key, chunks, vectors)}")


@app.command()
def evaluate(
    queries: Path = Path("data/evaluation_queries.json"),
    output: Path = Path("outputs/benchmark.json"),
    top_k: int = 5,
    repetitions: int = 100,
):
    report = benchmark(
        store(), embedding_model(), json.loads(queries.read_text()), top_k, repetitions
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    typer.echo(json.dumps({k: v for k, v in report.items() if k != "summary"}, indent=2))
    typer.echo(f"Fastest: {report['summary']['fastest_index']}")


@app.command()
def ask(
    question: str,
    index: str = "hnsw",
    candidates: int = 20,
    top_k: int = 5,
    output: Path = Path("outputs/answer.docx"),
):
    if index not in INDEX_CONFIGS:
        raise typer.BadParameter(f"index must be one of {list(INDEX_CONFIGS)}")
    model = embedding_model()
    vector = embed_query(model, question)
    hits = store().search(index, vector, candidates)
    reranked = rerank_bm25(question, hits, top_k)
    answer = answer_question(question, reranked, os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
    benchmark_path = Path("outputs/benchmark.json")
    benchmark_report = json.loads(benchmark_path.read_text()) if benchmark_path.exists() else None
    pages_path, chunks_path = Path("work/pages.jsonl"), Path("work/chunks-v2.jsonl")
    corpus_stats = None
    if pages_path.exists() and chunks_path.exists():
        pages = [json.loads(line) for line in pages_path.read_text().splitlines()]
        corpus_stats = {
            "documents": len({page["source"] for page in pages}),
            "pages": len(pages),
            "tables": sum(len(page["tables"]) for page in pages),
            "images": sum(len(page.get("images", [])) for page in pages),
            "chunks": sum(1 for _ in chunks_path.open()),
            "embedding_model": os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        }
    write_report_docx(
        question,
        answer,
        reranked,
        output,
        benchmark_report=benchmark_report,
        corpus_stats=corpus_stats,
    )
    typer.echo(answer)
    typer.echo(f"DOCX written to {output}")


if __name__ == "__main__":
    app()
