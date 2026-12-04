# go-docs-rag

**Go stdlib docs RAG with an eval-gated CI.**

[![CI](https://github.com/Hakim-CS/go-docs-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Hakim-CS/go-docs-rag/actions/workflows/ci.yml)
![Go](https://img.shields.io/badge/go-1.26-00ADD8?logo=go)
![License: MIT](https://img.shields.io/badge/license-MIT-blue)

Ask a question about the Go standard library and get an answer drawn from the real package docs (`go doc -all` for 25 packages), with the source file cited, or a plain "the docs don't cover this" when nothing relevant is found. Written in Go on PostgreSQL + pgvector. It works with any OpenAI-compatible model server (Ollama by default).

The main part is the eval. 232 hand-labelled questions run through the same retriever the app uses, on every pull request. CI fails if recall, MRR or abstention drops below the committed baseline. A change counts as an improvement only when a paired test (McNemar, bootstrap CI) supports it. Of the six retrieval changes tested so far, three were not shipped because the paired test did not support them.

## Results

| Recall@1 | Recall@5 | MRR@5 | Out-of-scope refused | Separation AUC | Query latency p50 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.584 | 0.822 | 0.680 | 15 / 30 | 0.984 | 42 ms |

202 in-scope and 30 out-of-scope questions, 1,923 chunks, `nomic-embed-text`, k = 5, local Ollama. The 85 identifier questions (`sql.ErrNoRows`, `strings.CutPrefix`) are easy for vector search and lift the totals: on the original 117 plain-language questions, Recall@5 is 0.709.

Where it still fails:

- **Ranking.** 31 of the 36 misses find the right file but rank the wrong passage first.
- **Near-domain refusal.** Only 4 of 18 questions about libraries the docs don't cover (errgroup, YAML, bcrypt) are refused. They score as close to the docs as real questions do.

Full tables, per-slice numbers and the relevance-floor trade-off: [docs/eval.md](docs/eval.md).

## How it works

```mermaid
flowchart LR
    subgraph ingest ["Ingest"]
        corpus["corpus/*.txt<br/>go doc -all, 25 packages"] --> chunk["Chunk: one per declaration,<br/>each led by its package line"]
        upload["Uploads<br/>.txt, .md, images"] --> chunk
        chunk --> embed["Embed<br/>nomic-embed-text"]
        embed --> db[("Postgres + pgvector<br/>HNSW cosine index")]
    end

    subgraph query ["Query"]
        q["Question"] --> rw["Rewrite a follow-up<br/>into a standalone query"]
        rw --> qe["Embed query"]
        qe --> top["Top-5 search"]
        db --> top
        top --> gate{"Best hit<br/>≥ 0.55?"}
        gate -- "yes: 5 excerpts" --> llm["LLM, streamed<br/>REPL or web chat"]
        gate -- "no: no excerpts" --> llm
        llm --> ans["Answer citing source files,<br/>or 'the docs don't cover this'"]
    end

    subgraph ci ["CI eval gate, every PR"]
        golden["eval/golden.jsonl<br/>232 labelled questions"] --> same["Same rag.Retriever"]
        same --> metrics["Recall@1, Recall@5,<br/>MRR, abstention"]
        metrics --> base{"Within tolerance of<br/>eval/baseline.json?"}
        base -- no --> fail["PR fails"]
    end

    same -. same code path .- top
```

- **Chunking.** `go doc` output is split into one chunk per declaration, and every chunk starts with the `package x // import "x"` line. This one change took Recall@5 from 0.573 to 0.718. Other text (uploads, notes) uses ~1000-byte windows.
- **Store.** One Postgres table with an HNSW cosine index and JSONB metadata. The index is searched with `hnsw.ef_search` 800, so it returns the same top-5 as an exact scan; every eval report checks this. Re-ingesting a file replaces its chunks in one transaction, so a failed embed leaves the old version intact.
- **Relevance floor.** If even the best chunk scores below 0.55, the model gets no excerpts and the system prompt tells it to say the docs don't cover the question. The model is asked to cite source files; the citations are not yet verified (see [Roadmap](#roadmap)).
- **Providers.** Any OpenAI-compatible endpoint (Ollama, OpenAI, LM Studio, vLLM). Chat and embeddings can point at different hosts.
- **Interfaces.** Terminal REPL, web chat with SSE streaming at `/chat`, document and image upload, `/healthz` and `/readyz`.

## What was tried

Each change was compared question by question with the build before it. The two hybrid attempts and the `ef_search` value had their decision rule written down before the first run.

| Change | Result | Shipped |
| --- | --- | :---: |
| [Declaration-aware chunking](docs/experiments.md#change-declaration-aware-chunking-shipped) | Recall@5 0.573 → 0.718, MRR +0.123 [95% CI +0.036, +0.205], McNemar p = 0.005 | Yes |
| [Wider HNSW search + index check](docs/experiments.md#change-a-wider-hnsw-search-and-an-index-check-in-the-report-shipped) | The eval's numbers depended on the index: on a churned database the old setting lost 11 hits against exact search (p = 0.001). Now 1 | Yes |
| [Floor gates the question, not each hit](docs/experiments.md#change-the-relevance-floor-gates-the-question-shipped-no-metric-change) | No metric change at 0.55. Keeps low-cosine keyword hits for hybrid search | Yes |
| [Embedding task prefixes](docs/experiments.md#experiment-embedding-task-prefixes-no-significant-gain-not-shipped) | No significant gain, tested twice. A swapped-prefix control showed the eval can detect a prefix mistake | No |
| [Hybrid full-text + vector (RRF)](docs/experiments.md#experiment-hybrid-full-text--vector-search-no-significant-gain-not-shipped) | Best variant +6 −1 on Recall@5, p = 0.125. The textbook OR query was significantly worse | No |
| [Hybrid, second attempt](docs/experiments.md#experiment-hybrid-search-second-attempt-no-gain-not-shipped) | MRR −0.005 [−0.033, +0.023]. It traded rank 1 for recall | No |

Details, controls and how to reproduce each row: [docs/experiments.md](docs/experiments.md).

## Quick start

### With Docker (nothing else to install)

Requirements: Docker with Compose. Tested on Docker Desktop, CPU only, 8 GB of memory.

```sh
git clone https://github.com/Hakim-CS/go-docs-rag.git
cd go-docs-rag
cp .env.example .env     # set POSTGRES_PASSWORD
docker compose up        # or `make up` to run it in the background
```

Then open <http://localhost:8080/chat>.

The first start downloads the Ollama image and two models (gemma3 3.4 GB, nomic-embed-text 274 MB), then indexes `corpus/`. Wait for the log line `seeded /app/corpus: 25 indexed`: until then, answers miss some sources. On a 20-core CPU, indexing took 5 minutes and the first answer 45 seconds. Later starts took 7 seconds, because the models stay in a volume and unchanged files are skipped.

- If a local Postgres already uses port 5432, set `POSTGRES_PORT` in `.env`.
- The page shows no upload buttons in Docker: uploads need `UPLOAD_API_KEY` and `curl` ([reference](docs/reference.md)).
- `docker compose down` stops everything and keeps the data. `docker compose down -v` also deletes the database and the models.

### With Go and a local Ollama

Requirements: Go 1.26+, Docker (for Postgres), and [Ollama](https://ollama.com) or any OpenAI-compatible provider.

```sh
cp .env.example .env     # set a local Postgres password in both places
ollama pull gemma3
ollama pull nomic-embed-text
docker compose up -d postgres
SEED_DIR=./corpus go run ./cmd/rag
```

Then use the terminal prompt or open <http://127.0.0.1:8080/chat>. Files dropped into `documents/` are indexed too, and moved to `documents/processed/`.

Run the eval:

```sh
docker compose --profile eval up -d eval-db   # `make eval` runs this line and the next
go run ./cmd/eval                          # report + gate against eval/baseline.json
go run ./cmd/eval -out a.json              # also save per-question results
go run ./cmd/eval -compare a.json b.json   # paired: flips, McNemar p, MRR bootstrap CI
```

All flags are in [docs/eval.md](docs/eval.md#running-it). Configuration, the HTTP API and tests are in [docs/reference.md](docs/reference.md).

## Project layout

| Path | Responsibility |
| --- | --- |
| `cmd/rag` | The app: REPL + web server + ingest watcher. `-serve` runs it without the REPL (the Docker image does). |
| `cmd/eval` | Retrieval eval and CI gate. |
| `cmd/corpus` | Regenerates `corpus/` from `go doc`. |
| `app/` | Wiring and lifecycle. |
| `ingest/` | Chunking, embedding, startup indexing (`SEED_DIR`), directory watcher. |
| `rag/` | Query rewriting, retrieval, prompt context. |
| `vector/`, `vector/pgvector/` | Store interface and Postgres implementation. |
| `llm/` | OpenAI-compatible chat, embedding and vision clients. |
| `web/` | HTTP handlers, SSE, upload, injection filter, chat UI. |
| `eval/` | Golden question set and committed baseline. |

## Known limitations

- **The eval scores retrieval, not answers.** There is no answer-level eval yet, and declaration chunks are small (median 297 bytes), so each excerpt gives the model less context.
- **The client owns the conversation history.** The server rejects client-sent `system` messages, but a client can still forge `assistant` turns. Server-side sessions would close this.
- **Uploaded documents are retrieved into the prompt**, so anyone allowed to upload can attempt indirect prompt injection. Uploads need `UPLOAD_API_KEY` or a loopback bind, and they are stored under their own `upload/` source, so they can't replace a corpus document. The regex filter in `web/injection.go` is a tripwire, not a security boundary.
- **Abstention is measured on only 30 questions**, and the CI gate allows two questions of noise there. A gate on the separation AUC would be sharper ([details](docs/eval.md#the-ci-gate)).
- Only `go doc` text is split on declarations; other documents use byte windows, and the overlap start isn't snapped to a word boundary. Conversation history is in memory only.

## Roadmap

Each step is judged by the eval, not by intuition:

1. **Decide the floor.** On the corrected index the dev-split rule picks 0.525, not 0.55 ([trade-off](docs/eval.md#relevance-floor)).
2. **LLM rerank of the top 20 (in progress).** Hybrid search found passages at rank 2 to 5 that a reranker could promote. The eval can already run it (`-rerank llm`, with `-rerank shuffle` as the negative control); the app does not use it, and it is not measured yet. Then an embedding-model bake-off. Each ships only if `-compare` shows a significant gain.
3. **Verified citations:** structured sources in the SSE stream, checked against the chunks actually supplied.
4. **Server-side sessions**, so a client can't forge `assistant` turns.

## License

MIT. See [LICENSE](LICENSE). `corpus/` is derived from Go documentation © The Go Authors, BSD-style licence.
