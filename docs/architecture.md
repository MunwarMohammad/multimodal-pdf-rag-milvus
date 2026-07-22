# Architecture and design decisions

## Extraction

PyMuPDF supplies page text and embedded images. pdfplumber extracts tables and converts them to Markdown so their structure remains visible to the embedding model. Image files are saved separately; nearby text blocks become figure context, and Tesseract adds OCR when installed.

## Semantic chunking

The chunker splits page text into sentences, embeds adjacent units, and calculates cosine distance. A boundary is created when the distance reaches the page's configured percentile threshold. Hard size limits prevent large extracted tables from producing oversized chunks.

## Embeddings

`BAAI/bge-small-en-v1.5` creates normalized dense vectors. Retrieval queries use the BGE search instruction prefix; stored document embeddings remain unprefixed.

## Milvus indexes

- **FLAT:** exhaustive cosine search and exact-neighbor baseline.
- **HNSW:** graph-based approximate nearest-neighbor search using `M=16` and `efConstruction=200`.
- **IVF_FLAT:** centroid-based inverted-file search using `nlist=128` and `nprobe=16`.

Each index uses a separate collection containing identical vectors. Inserts are explicitly flushed before index construction, and collection state is loaded before searching.

## Evaluation

The benchmark warms each index and measures repeated wall-clock searches. FLAT supplies exact top-k neighbors for ANN Recall@k. Human answer terms provide Hit@k and MRR. The JSON output retains every retrieved chunk and cosine score.

## Reranking

Candidate passages are deduplicated before reranking. Min-max-normalized cosine and BM25 scores are combined with equal weights, preserving semantic relevance while promoting lexical matches.

## Generation

The prompt restricts answers to retrieved context and requests filename/page citations. OpenAI generation is used when configured. Otherwise, local FLAN-T5 generates independently from the top three passages and majority voting selects the answer.

## Report generation

The final Word report includes corpus statistics, benchmark results, the question, generated answer, citations, similarity scores, and evidence excerpts. Reports should be rendered with LibreOffice and inspected before delivery.
