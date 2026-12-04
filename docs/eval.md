# The retrieval eval

`cmd/eval` indexes `corpus/` into a throwaway database and runs every question in `eval/golden.jsonl` through the same `rag.Retriever` the app uses. CI runs it on every pull request and every push to `main`, and fails when a metric drops below `eval/baseline.json`. The changes it judged are in [experiments.md](experiments.md).

## Current results

Measured by `go run ./cmd/eval` over 202 in-scope and 30 out-of-scope questions (`eval/golden.jsonl`), 25 stdlib packages / 1,923 chunks, `nomic-embed-text`, k=5:

| Metric | All questions | Original 117 in-scope | Identifier (50) | Opaque identifier (35) |
| --- | ---: | ---: | ---: | ---: |
| Recall@1 | 0.584 | 0.402 | 0.900 | 0.743 |
| Recall@5 | 0.822 | 0.709 | 1.000 | 0.943 |
| MRR@5 | 0.680 | 0.524 | 0.950 | 0.815 |

| Metric | Value |
| --- | ---: |
| Out-of-scope abstention | 0.500 |
| Misses: right file / wrong file | 31 / 5 |
| Separation AUC (best score, in- vs out-of-scope) | 0.984 |
| Index matches exact search (top-5 scores) | 232 / 232 |
| Query latency p50 / p95 (embed + search, local Ollama) | 42 ms / 51 ms |

**The jump from 0.709 to 0.822 is not an improvement.** It comes from adding 85 identifier-style questions that vector search handles well; the original 117 give exactly the old numbers (the second column). The baseline was re-written for the larger set, so older numbers in these docs (0.709, 147 questions) refer to the original set.

These are honest numbers for dense vector search over declaration-aware chunks, not a finished system. The eval shows *where* it still fails:

- **Mostly ranking.** 31 of the 36 misses retrieve the right file but rank the wrong passage higher. The other 5 retrieve a different file altogether (it was 1 before the [chunking change](experiments.md#change-declaration-aware-chunking-shipped)).
- **Identifier questions are nearly solved, but not at rank 1.** Dense search finds all 50 named-API questions in the top 5 and 33 of 35 opaque ones (`sql.ErrNoRows`, `slog.LevelWarn`), because every chunk starts with the declaration and the question repeats its name. The room left is ranking: Recall@1 is 0.900 and 0.743. A keyword leg could only help there through MRR and Recall@1, not Recall@5; the [second hybrid attempt](experiments.md#experiment-hybrid-search-second-attempt-no-gain-not-shipped) tested exactly that and did not.
- **Near-domain questions.** Only 4 of the 18 questions about libraries and tools these packages don't document (errgroup, YAML, bcrypt, pprof) are refused; they score as close to the docs as real questions do.

That is what the next retrieval changes target (see the [Roadmap](../README.md#roadmap)), and the gate makes each one prove itself.

## How a question is scored

- A retrieved chunk is **relevant** when it comes from the labelled source file *and* contains the labelled phrase. Labelling by phrase instead of chunk ID keeps the set valid when chunking changes, and every label is checked against the corpus at startup, so a typo can't silently become a guaranteed miss.
- Out-of-scope questions have no source; they pass when retrieval returns nothing. Most of them are near-domain: Go questions about libraries and tools these 25 packages don't document, which are much harder to refuse than unrelated questions.
- The report splits misses into *right file* (a ranking problem) and *wrong file* (a coverage problem), so each change can target the one that dominates.
- The eval refuses to run on an index embedded with a different model or document prefix than the current settings (each chunk records its `embed_scheme`).
- The report has a row `Index matches exact search (top-5 scores)` that compares the HNSW index with a sequential scan for every question. Below N / N the numbers depend on the index, not only on the embeddings and chunking (see [the HNSW change](experiments.md#change-a-wider-hnsw-search-and-an-index-check-in-the-report-shipped)).

`corpus/` is generated from the Go toolchain's own docs (`go run ./cmd/corpus`, which calls `go doc -all`) and committed, so the eval is reproducible offline.

## Identifier slices

85 questions carry a `kind` and are reported on their own row; `-compare` adds a paired McNemar and MRR interval per kind. `"identifier"` (50) names an API whose doc says what it does (`time.ParseDuration`, `sync.Map CompareAndSwap`, `strings.CutPrefix`); `"opaque"` (35) names an error, constant or terse function (`sql.ErrNoRows`, `http.StatusTeapot`, `slog.LevelWarn`). They are written the way a developer types a name, not copied from the doc wording. Names that exist in several packages (`strings.EqualFold`, `bytes.EqualFold`) spell out the package, so each label has one right file. The first slice was built to test hybrid search, and it was saturated (Recall@5 1.000), so the opaque one was added; both are in the normal run, not separate gates.

## Relevance floor

The floor gates the question, not each hit. When even the best chunk scores below `RETRIEVAL_MIN_SCORE` (0.55), nothing is returned and the model is told to say the docs don't cover the question; otherwise all top-k chunks go to the model.

0.55 was the highest floor that lost no in-scope hit on the *dev* half (`-split dev -sweep`) on the original index; the other half is only used for reporting. On the corrected index that rule picks 0.525, because one dev question scores 0.5467. That would refuse 5 fewer out-of-scope questions (abstention 0.500 → 0.333) to keep one in-scope hit, so 0.55 stays until that is decided. On the test half 0.55 gives recall@5 0.656 and refuses 6 of 14 out-of-scope questions; on all questions it refuses 15 of 30 (11 of the 12 unrelated ones, 4 of the 18 near-domain ones).

The gap is a threshold problem, not a ranking one: the best score ranks in-scope above out-of-scope questions 97.2% of the time (AUC), but a floor high enough to refuse more also drops real answers. On an accurate index, moving the floor from 0.55 to 0.575 refuses 7 more out-of-scope questions (15 → 22 of 30) and loses 2 in-scope hits (recall@5 0.709 → 0.692).

## The CI gate

CI fails if recall@1, recall@k, MRR or abstention falls below `eval/baseline.json` by more than the larger of 0.02 and two questions. Two questions is 0.067 of abstention (30 questions) but under 0.02 of recall (117+), so only abstention gets the wider margin. Improvements are accepted by re-running with `-write-baseline` and committing the new file.

**The abstention gate has a wider margin, not a sharper one.** One out-of-scope question is worth 0.033 of abstention, and 7 of the 30 score within 0.01 of the 0.55 floor (0.543 to 0.558), so a small difference in embeddings (another Ollama build, a CPU instead of a GPU) can move several at once. The gate allows two questions (0.067) instead of a flat 0.02, which absorbs that noise, but it also means a real loss of one or two refusals passes. A gate on the separation AUC, which does not depend on the floor, would be sharper; it is not done.

## Running it

```sh
docker compose --profile eval up -d eval-db
go run ./cmd/eval                  # report + gate against eval/baseline.json
go run ./cmd/eval -skip-ingest     # reuse the indexed corpus while iterating
go run ./cmd/eval -sweep           # recall vs abstention for each min-score value
go run ./cmd/eval -write-baseline  # accept the current numbers
go run ./cmd/eval -split dev -sweep            # tune the floor on half the questions
go run ./cmd/eval -split test                  # report on the other half
go run ./cmd/eval -out a.json                  # also save per-question results
go run ./cmd/eval -compare a.json b.json       # flips, McNemar p, MRR bootstrap CI, AUC
go run ./cmd/eval -rerank llm -out b.json      # experiment: LLM rerank of the top 20 (-rerank shuffle is the control)
```

The full ingest takes about 3 minutes on local Ollama; use `-skip-ingest` while iterating on query-side code.
