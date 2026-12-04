# Reference

## Configuration

| Variable | Purpose |
| --- | --- |
| `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL` | Chat endpoint. Ollama: `http://localhost:11434/v1`, key `ollama`. |
| `EMBEDDING_BASE_URL`, `EMBEDDING_API_KEY`, `EMBEDDING_MODEL` | Embedding endpoint; defaults to the chat endpoint. |
| `EMBEDDING_DIM` | Must match the embedding model (768 for `nomic-embed-text`). Fixed into the schema on first run. |
| `EMBEDDING_QUERY_PREFIX`, `EMBEDDING_DOCUMENT_PREFIX` | Text prepended before embedding (default none; see the [prefix experiment](experiments.md#experiment-embedding-task-prefixes-no-significant-gain-not-shipped)). |
| `RETRIEVAL_MIN_SCORE` | Similarity floor on the best retrieved chunk: below it the question counts as out of scope (default 0.55, 0 disables). |
| `DATABASE_URL`, `POSTGRES_PASSWORD` | App database; the compose file reads the password. |
| `EVAL_DATABASE_URL` | Eval database (truncated on every run). |
| `SYSTEM_PROMPT_FILE` | System prompt, default `prompts/system-custom.md`. |
| `INGEST_DIR`, `PROCESSED_DIR`, `IMAGES_DIR` | Watched folder, archive folder, uploaded images. |
| `HTTP_ADDR` | Web server address (default `127.0.0.1:8080`). |
| `VISION_MODEL` | Optional model for `/api/caption`. |

Changing the embedding model or dimension requires a fresh table: `docker compose down -v` (this deletes the local database volume) and re-ingest. Changing the document prefix only needs a re-ingest; the app logs a warning at startup when stored chunks were embedded differently.

## HTTP API

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/chat` | Browser chat UI. |
| `POST` | `/api/chat/stream` | `{"messages":[...]}` → SSE `delta` / `done` / `error` events. Only `user`/`assistant` roles are accepted. |
| `POST` | `/api/upload` | Ingest a `.txt` / `.md` file. |
| `POST` | `/api/upload/image` | Ingest an image by its description. |
| `POST` | `/api/caption` | Caption an image (when `VISION_MODEL` is set). |
| `GET` | `/images/{file}` | Uploaded images (no directory listing). |
| `GET` | `/healthz`, `/readyz` | Liveness and readiness. |

## Tests

```sh
go test -race ./...
# include the Postgres integration test:
TEST_DATABASE_URL=postgres://rag:eval@localhost:5433/rag_eval?sslmode=disable go test ./...
```
