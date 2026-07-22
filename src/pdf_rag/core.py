from __future__ import annotations

import io
import json
import math
import os
import re
import shutil
import statistics
import time
import uuid
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

import fitz
import numpy as np
import pdfplumber
from PIL import Image
from pymilvus import DataType, MilvusClient
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


@dataclass
class PageRecord:
    source: str
    page: int
    text: str
    tables: list[str]
    image_text: list[str]
    images: list[str] = field(default_factory=list)

    @property
    def combined_text(self) -> str:
        parts = [self.text]
        if self.tables:
            parts.append("TABLES\n" + "\n\n".join(self.tables))
        if self.image_text:
            parts.append("IMAGE OCR\n" + "\n\n".join(self.image_text))
        return "\n\n".join(p for p in parts if p.strip())


@dataclass
class Chunk:
    chunk_id: str
    source: str
    page: int
    text: str


def _table_to_markdown(table: list[list[object | None]]) -> str:
    rows = [[str(cell or "").replace("\n", " ").strip() for cell in row] for row in table]
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    rows = [row + [""] * (width - len(row)) for row in rows]
    return "\n".join(
        ["| " + " | ".join(rows[0]) + " |", "| " + " | ".join(["---"] * width) + " |"]
        + ["| " + " | ".join(row) + " |" for row in rows[1:]]
    )


def extract_pdfs(pdf_dir: Path, output_jsonl: Path, min_pages: int = 200, ocr: bool = True) -> list[PageRecord]:
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if len(pdfs) < 2:
        raise ValueError(f"Expected multiple PDFs in {pdf_dir}; found {len(pdfs)}")
    total_pages = sum(fitz.open(path).page_count for path in pdfs)
    if total_pages < min_pages:
        raise ValueError(f"Corpus has {total_pages} pages; assignment requires at least {min_pages}")

    if ocr:
        try:
            import pytesseract
        except ImportError as exc:
            raise RuntimeError("Install pytesseract, or run extraction with --no-ocr") from exc
        if shutil.which("tesseract") is None:
            ocr = False

    image_root = output_jsonl.parent / "images"

    records: list[PageRecord] = []
    for pdf_path in pdfs:
        doc = fitz.open(pdf_path)
        with pdfplumber.open(pdf_path) as plumber:
            for page_number, page in enumerate(doc, start=1):
                text = page.get_text("text", sort=True).strip()
                tables = [
                    rendered
                    for table in plumber.pages[page_number - 1].extract_tables()
                    if (rendered := _table_to_markdown(table))
                ]
                image_text: list[str] = []
                images: list[str] = []
                blocks = page.get_text("blocks", sort=True)
                for image_number, image_info in enumerate(page.get_images(full=True), start=1):
                    xref = image_info[0]
                    extracted = doc.extract_image(xref)
                    raw = extracted.get("image")
                    if not raw:
                        continue
                    width, height = extracted.get("width", 0), extracted.get("height", 0)
                    if width * height < 10_000:
                        continue
                    image_dir = image_root / pdf_path.stem
                    image_dir.mkdir(parents=True, exist_ok=True)
                    image_path = image_dir / f"page-{page_number:04d}-image-{image_number:02d}.{extracted.get('ext', 'bin')}"
                    image_path.write_bytes(raw)
                    images.append(str(image_path.relative_to(output_jsonl.parent)))

                    captions: list[str] = []
                    for image_rect in page.get_image_rects(xref):
                        nearby = []
                        for block in blocks:
                            block_rect = fitz.Rect(block[:4])
                            vertical_gap = min(abs(block_rect.y0 - image_rect.y1), abs(image_rect.y0 - block_rect.y1))
                            horizontal_overlap = max(0, min(block_rect.x1, image_rect.x1) - max(block_rect.x0, image_rect.x0))
                            if vertical_gap <= 120 and horizontal_overlap > 0:
                                nearby.append((vertical_gap, block[4].strip()))
                        captions.extend(value for _, value in sorted(nearby)[:3] if value)
                    context = " ".join(dict.fromkeys(captions))
                    descriptor = f"Extracted image: {images[-1]} ({width}x{height}px)."
                    if context:
                        descriptor += f" Nearby figure context: {context}"
                    image_text.append(descriptor)

                    if ocr:
                        recognized = pytesseract.image_to_string(Image.open(io.BytesIO(raw))).strip()
                        if recognized:
                            image_text.append(f"Image OCR: {recognized}")
                records.append(PageRecord(pdf_path.name, page_number, text, tables, image_text, images))

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
    return records


def load_pages(path: Path) -> list[PageRecord]:
    return [PageRecord(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n{2,}", text) if s.strip()]


def _split_long_unit(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    words = text.split()
    pieces: list[str] = []
    current: list[str] = []
    for word in words:
        if current and len(" ".join(current)) + len(word) + 1 > max_chars:
            pieces.append(" ".join(current))
            current = []
        current.append(word)
    if current:
        pieces.append(" ".join(current))
    return pieces


def semantic_chunk_pages(
    pages: Sequence[PageRecord], model: SentenceTransformer, max_chars: int = 1800,
    min_chars: int = 300, break_percentile: float = 85,
) -> list[Chunk]:
    """Split at large semantic changes, while enforcing practical size limits."""
    chunks: list[Chunk] = []
    for page in pages:
        sentences = [
            piece
            for sentence in _sentences(page.combined_text)
            for piece in _split_long_unit(sentence, max_chars)
        ]
        if not sentences:
            continue
        vectors = model.encode(sentences, normalize_embeddings=True, show_progress_bar=False)
        distances = [1.0 - float(np.dot(vectors[i], vectors[i + 1])) for i in range(len(vectors) - 1)]
        threshold = float(np.percentile(distances, break_percentile)) if distances else math.inf
        current: list[str] = []
        for i, sentence in enumerate(sentences):
            if current and len(" ".join(current)) + len(sentence) + 1 > max_chars:
                text = " ".join(current).strip()
                chunks.append(Chunk(str(uuid.uuid4()), page.source, page.page, text))
                current = []
            current.append(sentence)
            size = len(" ".join(current))
            semantic_break = i < len(distances) and distances[i] >= threshold and size >= min_chars
            hard_break = size >= max_chars
            if semantic_break or hard_break:
                text = " ".join(current).strip()
                chunks.append(Chunk(str(uuid.uuid4()), page.source, page.page, text))
                current = []
        if current:
            text = " ".join(current).strip()
            if (
                chunks
                and len(text) < min_chars
                and chunks[-1].source == page.source
                and chunks[-1].page == page.page
                and len(chunks[-1].text) + len(text) + 1 <= max_chars
            ):
                chunks[-1].text += " " + text
            else:
                chunks.append(Chunk(str(uuid.uuid4()), page.source, page.page, text))
    return chunks


def save_chunks(chunks: Sequence[Chunk], output_jsonl: Path) -> None:
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    return [Chunk(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]


INDEX_CONFIGS = {
    "flat": ("FLAT", {}),
    "hnsw": ("HNSW", {"M": 16, "efConstruction": 200}),
    "ivf": ("IVF_FLAT", {"nlist": 128}),
}
SEARCH_CONFIGS = {
    "flat": {},
    "hnsw": {"ef": 128},
    "ivf": {"nprobe": 16},
}
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
PROMPT_TEMPLATE = """You are a document question-answering assistant.
Use only the supplied context. If the answer is absent, say that the documents do not contain it.
Cite every substantive claim as [filename, page N].

Context:
{context}

Question: {question}
Answer:"""


def embed_query(model: SentenceTransformer, query: str) -> list[float]:
    return model.encode(QUERY_INSTRUCTION + query, normalize_embeddings=True).tolist()


class MilvusStore:
    def __init__(self, uri: str, token: str = "") -> None:
        if uri.endswith(".db"):
            raise ValueError("Milvus Lite supports only FLAT; use standalone Milvus for this assignment")
        self.client = MilvusClient(uri=uri, token=token or None)

    @staticmethod
    def collection_name(index_key: str) -> str:
        return f"pdf_rag_{index_key}"

    def rebuild(self, index_key: str, chunks: Sequence[Chunk], vectors: np.ndarray) -> str:
        name = self.collection_name(index_key)
        if self.client.has_collection(name):
            self.client.drop_collection(name)
        schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=64)
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=int(vectors.shape[1]))
        schema.add_field("text", DataType.VARCHAR, max_length=65535)
        schema.add_field("source", DataType.VARCHAR, max_length=1024)
        schema.add_field("page", DataType.INT64)
        self.client.create_collection(collection_name=name, schema=schema)
        rows = [
            {"id": c.chunk_id, "vector": v.tolist(), "text": c.text, "source": c.source, "page": c.page}
            for c, v in zip(chunks, vectors, strict=True)
        ]
        for start in range(0, len(rows), 500):
            self.client.insert(name, rows[start : start + 500])
        self.client.flush(name)
        index_type, params = INDEX_CONFIGS[index_key]
        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name="vector", index_name=f"{index_key}_vector_idx", index_type=index_type,
            metric_type="COSINE", params=params,
        )
        self.client.create_index(name, index_params=index_params)
        self.client.load_collection(name)
        return name

    def search(self, index_key: str, vector: Sequence[float], top_k: int = 5) -> list[dict]:
        raw = self.client.search(
            collection_name=self.collection_name(index_key), data=[list(vector)], anns_field="vector",
            limit=top_k, search_params={"metric_type": "COSINE", "params": SEARCH_CONFIGS[index_key]},
            output_fields=["text", "source", "page"],
        )[0]
        return [
            {"id": hit["id"], "score": float(hit["distance"]), **hit["entity"]}
            for hit in raw
        ]


def reciprocal_rank(ids: Sequence[str], relevant_ids: set[str]) -> float:
    return next((1.0 / rank for rank, item in enumerate(ids, 1) if item in relevant_ids), 0.0)


def _hit_is_relevant(hit: dict, query: dict) -> bool:
    if hit["id"] in set(query.get("relevant_ids", [])):
        return True
    terms = [term.lower() for term in query.get("answer_terms", [])]
    return bool(terms) and all(term in hit["text"].lower() for term in terms)


def benchmark(
    store: MilvusStore, model: SentenceTransformer, queries: Sequence[dict], top_k: int = 5,
    repetitions: int = 5,
) -> dict:
    prepared: list[tuple[dict, list[float], list[str]]] = []
    for query in queries:
        qvec = embed_query(model, query["query"])
        exact_ids = [row["id"] for row in store.search("flat", qvec, top_k)]
        prepared.append((query, qvec, exact_ids))

    results: dict[str, dict] = {}
    for index_key in INDEX_CONFIGS:
        latencies: list[float] = []
        ann_recalls: list[float] = []
        answer_hits: list[float] = []
        recalls: list[float] = []
        mrrs: list[float] = []
        details: list[dict] = []
        for query, qvec, exact_ids in prepared:
            retrieved: list[dict] = []
            store.search(index_key, qvec, top_k)  # warm-up; excluded from timing
            for _ in range(repetitions):
                started = time.perf_counter()
                retrieved = store.search(index_key, qvec, top_k)
                latencies.append((time.perf_counter() - started) * 1000)
            ids = [row["id"] for row in retrieved]
            ann_recall = len(set(exact_ids).intersection(ids)) / max(len(exact_ids), 1)
            ann_recalls.append(ann_recall)
            relevant = set(query.get("relevant_ids", []))
            labeled_recall = len(relevant.intersection(ids)) / len(relevant) if relevant else None
            relevance_flags = [_hit_is_relevant(hit, query) for hit in retrieved]
            answer_hit = float(any(relevance_flags))
            answer_hits.append(answer_hit)
            answer_mrr = next((1.0 / rank for rank, flag in enumerate(relevance_flags, 1) if flag), 0.0)
            if labeled_recall is not None:
                recalls.append(labeled_recall)
            if labeled_recall is not None or query.get("answer_terms"):
                mrrs.append(answer_mrr)
            details.append({
                "query": query["query"], "hits": retrieved,
                "ann_recall_at_k_vs_flat": ann_recall,
                "answer_hit_at_k": answer_hit,
                "answer_reciprocal_rank": answer_mrr,
                "labeled_recall_at_k": labeled_recall,
            })
        results[index_key] = {
            "mean_latency_ms": statistics.fmean(latencies),
            "p95_latency_ms": float(np.percentile(latencies, 95)),
            "ann_recall_at_k_vs_flat": statistics.fmean(ann_recalls),
            "answer_accuracy_at_k": statistics.fmean(answer_hits),
            "labeled_recall_at_k": statistics.fmean(recalls) if recalls else None,
            "labeled_mrr": statistics.fmean(mrrs) if mrrs else None,
            "queries": details,
        }
    fastest = min(results, key=lambda key: results[key]["mean_latency_ms"])
    results["summary"] = {"fastest_index": fastest, "top_k": top_k, "repetitions": repetitions}
    return results


def rerank_bm25(
    query: str, hits: Sequence[dict], top_k: int = 5, vector_weight: float = 0.5
) -> list[dict]:
    if not hits:
        return []
    unique_hits: list[dict] = []
    seen: set[tuple[str, int, str]] = set()
    for hit in hits:
        fingerprint = (
            hit["source"], hit["page"], re.sub(r"\W+", " ", hit["text"].lower())[:180]
        )
        if fingerprint not in seen:
            seen.add(fingerprint)
            unique_hits.append(hit)

    def tokenize(value: str) -> list[str]:
        return re.findall(r"\w+", value.lower())

    bm25 = BM25Okapi([tokenize(hit["text"]) for hit in unique_hits])
    bm25_scores = np.asarray(bm25.get_scores(tokenize(query)), dtype=float)
    vector_scores = np.asarray([hit["score"] for hit in unique_hits], dtype=float)

    def normalize(values: np.ndarray) -> np.ndarray:
        spread = values.max() - values.min()
        return (values - values.min()) / spread if spread else np.ones_like(values)

    combined = vector_weight * normalize(vector_scores) + (1 - vector_weight) * normalize(bm25_scores)
    ranked = sorted(
        zip(unique_hits, bm25_scores, combined, strict=True), key=lambda item: item[2], reverse=True
    )
    return [
        {**hit, "bm25_score": float(bm25_score), "rerank_score": float(score)}
        for hit, bm25_score, score in ranked[:top_k]
    ]


def answer_question(question: str, hits: Sequence[dict], model_name: str) -> str:
    context = "\n\n".join(
        f"[{hit['source']}, page {hit['page']}]\n{hit['text']}" for hit in hits
    )
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    if os.getenv("OPENAI_API_KEY"):
        from openai import OpenAI

        response = OpenAI().responses.create(model=model_name, input=prompt)
        return response.output_text

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    local_model = os.getenv("LOCAL_LLM_MODEL", "google/flan-t5-small")
    tokenizer = AutoTokenizer.from_pretrained(local_model)
    generator = AutoModelForSeq2SeqLM.from_pretrained(local_model)
    candidates: list[str] = []
    for hit in hits[:3]:
        local_prompt = (
            f"Context: {hit['text']}\nQuestion: {question}\n"
            "Answer concisely using only the context:"
        )
        encoded = tokenizer(local_prompt, return_tensors="pt", truncation=True, max_length=512)
        generated = generator.generate(**encoded, max_new_tokens=80, do_sample=False)
        candidates.append(tokenizer.decode(generated[0], skip_special_tokens=True).strip())
    answer = Counter(candidates).most_common(1)[0][0] if candidates else "No answer generated."
    sources = "; ".join(
        dict.fromkeys(f"{hit['source']}, page {hit['page']}" for hit in hits[:3])
    )
    return f"{answer}\n\nSources used: {sources}."


def write_report_docx(
    question: str,
    answer: str,
    hits: Sequence[dict],
    output: Path,
    benchmark_report: dict | None = None,
    corpus_stats: dict | None = None,
) -> None:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor

    doc = Document()
    section = doc.sections[0]
    section.top_margin = section.bottom_margin = Inches(1)
    section.left_margin = section.right_margin = Inches(1)
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name, normal.font.size = "Calibri", Pt(11)
    normal.paragraph_format.space_after, normal.paragraph_format.line_spacing = Pt(6), 1.1
    for name, size, color, before, after in [
        ("Heading 1", 16, "2E74B5", 16, 8), ("Heading 2", 13, "2E74B5", 12, 6),
        ("Heading 3", 12, "1F4D78", 8, 4),
    ]:
        style = styles[name]
        style.font.name, style.font.size, style.font.color.rgb = "Calibri", Pt(size), RGBColor.from_string(color)
        style.paragraph_format.space_before, style.paragraph_format.space_after = Pt(before), Pt(after)
    header = section.header.paragraphs[0]
    header.text = "MULTIMODAL PDF RAG | RETRIEVAL REPORT"
    header.runs[0].font.size = Pt(9)
    header.runs[0].font.color.rgb = RGBColor.from_string("667085")
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run("Generated retrieval result | Page ")
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    title = doc.add_paragraph()
    title.paragraph_format.space_after = Pt(4)
    run = title.add_run("Document Intelligence Report")
    run.bold, run.font.size, run.font.color.rgb = True, Pt(24), RGBColor.from_string("0B2545")
    subtitle = doc.add_paragraph("Semantic retrieval, reranking, and grounded generation")
    subtitle.paragraph_format.space_after = Pt(18)
    subtitle.runs[0].font.size, subtitle.runs[0].font.color.rgb = Pt(12), RGBColor.from_string("667085")
    if corpus_stats:
        doc.add_heading("Corpus and pipeline", level=1)
        for label, value in [
            ("Source documents", corpus_stats.get("documents")),
            ("Total pages", corpus_stats.get("pages")),
            ("Extracted tables", corpus_stats.get("tables")),
            ("Extracted images", corpus_stats.get("images")),
            ("Semantic chunks", corpus_stats.get("chunks")),
            ("Embedding model", corpus_stats.get("embedding_model")),
            ("Vector database", "Milvus standalone"),
            ("Reranker", "BM25"),
        ]:
            paragraph = doc.add_paragraph()
            paragraph.add_run(f"{label}: ").bold = True
            paragraph.add_run(str(value))

    if benchmark_report:
        doc.add_heading("Index benchmark", level=1)
        fastest = benchmark_report["summary"]["fastest_index"].upper()
        doc.add_paragraph(
            f"Fastest measured index: {fastest}. Results use "
            f"{benchmark_report['summary']['repetitions']} timed searches per evaluation query."
        )
        benchmark_table = doc.add_table(rows=1, cols=6)
        benchmark_table.autofit = False
        benchmark_widths = [
            Inches(0.8), Inches(1.0), Inches(1.0), Inches(1.0), Inches(1.35), Inches(1.35)
        ]
        for column, width in zip(benchmark_table.columns, benchmark_widths, strict=True):
            column.width = width
        labels = ["Index", "Mean ms", "P95 ms", "ANN R@5", "Answer accuracy", "MRR"]
        for cell, label, width in zip(
            benchmark_table.rows[0].cells, labels, benchmark_widths, strict=True
        ):
            cell.width, cell.text = width, label
            cell.paragraphs[0].runs[0].bold = True
            shading = OxmlElement("w:shd")
            shading.set(qn("w:fill"), "F2F4F7")
            cell._tc.get_or_add_tcPr().append(shading)
        for index_key in ("flat", "hnsw", "ivf"):
            result = benchmark_report[index_key]
            cells = benchmark_table.add_row().cells
            values = [
                index_key.upper(),
                f"{result['mean_latency_ms']:.3f}",
                f"{result['p95_latency_ms']:.3f}",
                f"{result['ann_recall_at_k_vs_flat']:.1%}",
                f"{result['answer_accuracy_at_k']:.1%}",
                f"{result['labeled_mrr']:.3f}",
            ]
            for cell, value, width in zip(cells, values, benchmark_widths, strict=True):
                cell.width, cell.text = width, value

    doc.add_heading("Question", level=1)
    doc.add_paragraph(question)
    doc.add_heading("Generated answer", level=1)
    doc.add_paragraph(answer)
    doc.add_page_break()
    doc.add_heading("Retrieved evidence", level=1)
    table = doc.add_table(rows=1, cols=5)
    table.autofit = False
    widths = [Inches(0.5), Inches(1.45), Inches(0.55), Inches(0.75), Inches(3.25)]
    for column, width in zip(table.columns, widths, strict=True):
        column.width = width
    headers = ["Rank", "Source", "Page", "Score", "Excerpt"]
    for cell, label, width in zip(table.rows[0].cells, headers, widths, strict=True):
        cell.width = width
        cell.text = label
        cell.paragraphs[0].runs[0].bold = True
        shading = OxmlElement("w:shd")
        shading.set(qn("w:fill"), "F2F4F7")
        cell._tc.get_or_add_tcPr().append(shading)
    header_properties = table.rows[0]._tr.get_or_add_trPr()
    header_properties.append(OxmlElement("w:tblHeader"))
    for rank, hit in enumerate(hits, 1):
        row = table.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        cells = row.cells
        excerpt = re.sub(r"\s+", " ", hit["text"]).strip()
        if len(excerpt) > 280:
            excerpt = excerpt[:280].rsplit(" ", 1)[0] + "..."
        values = [
            str(rank), hit["source"], str(hit["page"]),
            f"{hit.get('score', 0.0):.3f}", excerpt,
        ]
        for cell, value, width in zip(cells, values, widths, strict=True):
            cell.width, cell.text = width, value
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)
