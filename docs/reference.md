# Reference

## Configuration

| Variable | Purpose |
| --- | --- |
| `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL` | Chat endpoint. Ollama: `http://localhost:11434/v1`, key `ollama`. |
| `EMBEDDING_BASE_URL`, `EMBEDDING_API_KEY`, `EMBEDDING_MODEL` | Embedding endpoint; defaults to the chat endpoint. |
| `EMBEDDING_DIM` | Must match the embedding model (768 for `nomic-embed-text`). Fixed into the schema on first run. |
| `EMBEDDING_QUERY_PREFIX`, `EMBEDDING_DOCUMENT_PREFIX` | Text prepended before embedding (default none; see the [prefix experiment](experiments.md#experiment-embedding-task-prefixes-no-significant-gain-not-shipped)). |
| `RETRIEVAL_MIN_SCORE` | Similarity floor on the best retrieved chunk: below it the question counts as out of scope (default 0.55, 0 disables). |
| `DATABASE_URL`, `POSTGRES_PASSWORD`, `POSTGRES_PORT` | App database; the compose file reads the password and publishes Postgres on `127.0.0.1:${POSTGRES_PORT:-5432}`. Change the port (and `DATABASE_URL`) if a local Postgres already uses 5432. |
| `EVAL_DATABASE_URL` | Eval database (truncated on every run). |
| `SYSTEM_PROMPT_FILE` | System prompt, default `prompts/system-custom.md`. |
| `INGEST_DIR`, `PROCESSED_DIR`, `IMAGES_DIR` | Watched folder, archive folder, uploaded images. |
| `SEED_DIR` | Folder indexed at startup, for example `./corpus`. Its files are not moved. A file is skipped when the index already holds it with the same embedding scheme and the same content (SHA-256), so a restart only embeds what changed. Subfolders are ignored. Must differ from `INGEST_DIR`. Default empty (off). |
| `HTTP_ADDR` | Web server address (default `127.0.0.1:8080`). |
| `RAG_MODE` | `repl` (default): terminal chat plus the web server and watcher. `serve`: only the web server and watcher, until SIGINT or SIGTERM; the process exits with an error if the server cannot listen. The `-serve` flag does the same. |
| `VISION_MODEL` | Optional model for `/api/caption`. |
| `UPLOAD_API_KEY` | When set, `/api/upload`, `/api/upload/image` and `/api/caption` require `Authorization: Bearer <key>` (401 otherwise). When empty, those routes work only if `HTTP_ADDR` is a loopback address (`127.0.0.1`, `localhost`) and return 503 on any other bind. The chat page never sends the key, so it shows its upload buttons only when they work: a database is configured, no key is set and the bind is loopback (the image button also needs `IMAGES_DIR`). Otherwise upload with `curl` (below). |
| `CHAT_TIMEOUT` | Limit for one chat request, retrieval plus the streamed answer (Go duration, default `120s`). The query rewrite has its own 15 s limit and then falls back to the last user message. |
| `RATE_LIMIT_PER_MIN` | Requests per minute per client IP, counted across the chat and upload routes together (default 30; 429 when exceeded). The key is the TCP peer address, so behind a reverse proxy all clients share one budget. |

Changing the embedding model or dimension requires a fresh table: `docker compose down -v` (this deletes the local database volume) and re-ingest. Changing the document prefix only needs a re-ingest; the app logs a warning at startup when stored chunks were embedded differently.

## HTTP API

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/chat` | Browser chat UI. |
| `POST` | `/api/chat/stream` | `{"messages":[...]}` → SSE `delta` / `done` / `error` events. Only `user`/`assistant` roles are accepted. Requires `Content-Type: application/json` (415 otherwise) and a body of at most 1 MB (413). |
| `POST` | `/api/upload` | Ingest a `.txt` / `.md` file. It is stored as source `upload/<timestamp>-<name>`, so it never replaces a corpus document. |
| `POST` | `/api/upload/image` | Ingest an image by its description. |
| `POST` | `/api/caption` | Caption an image (when `VISION_MODEL` is set). |
| `GET` | `/images/{file}` | Uploaded images (no directory listing). |
| `GET` | `/healthz` | Liveness: the process is up. |
| `GET` | `/readyz` | Readiness: 200 when the vector store answers a ping within 2 s, 503 otherwise. |

The upload and caption routes need the key described under `UPLOAD_API_KEY`. The chat and upload routes are rate-limited per client IP. Error responses carry a generic message; the details go to the server log.

```sh
curl -H "Authorization: Bearer $UPLOAD_API_KEY" -F file=@notes.md http://127.0.0.1:8080/api/upload
```

## Tests

CI runs four jobs on every push and pull request: `test` (gofmt, vet, race tests, the Postgres tests), `lint` (golangci-lint v2.15.0, standard linters, config in `.golangci.yml`), `docker` (builds the image, checks `/healthz` and `/chat`, and that `docker stop` exits 0) and `eval` (the retrieval gate). The Makefile runs the same checks locally:

```sh
make test     # gofmt (tracked files), go vet, go test -race
make lint     # golangci-lint v2
make eval     # starts eval-db, then go run ./cmd/eval (embeds with the endpoint in .env)
```

```sh
go test -race ./...
# include the Postgres integration test:
TEST_DATABASE_URL=postgres://rag:eval@localhost:5433/rag_eval?sslmode=disable go test ./...
```
