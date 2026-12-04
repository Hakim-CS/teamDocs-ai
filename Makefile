# Everyday tasks. `up` and `down` need only Docker; test, lint and eval need Go.
.PHONY: up down test lint eval

# Postgres, Ollama (pulls the models on first run) and the app, rebuilt from
# the current code. Chat at http://localhost:8080/chat.
up:
	docker compose up -d --build

# Stops the stack. Volumes stay, so data and models survive.
down:
	docker compose down

# What the CI test job runs. gofmt checks tracked files only, so ignored
# local folders cannot fail it.
test:
	@out="$$(gofmt -l $$(git ls-files '*.go'))"; \
	if [ -n "$$out" ]; then echo "gofmt needed:"; echo "$$out"; exit 1; fi
	go vet ./...
	go test -race ./...

# Needs golangci-lint v2 (CI pins the version in .github/workflows/ci.yml).
lint:
	golangci-lint run

# Retrieval eval, gated on eval/baseline.json. Starts the throwaway eval-db
# (truncated on every run) and embeds with the endpoint in .env.
eval:
	docker compose --profile eval up -d --wait eval-db
	go run ./cmd/eval
