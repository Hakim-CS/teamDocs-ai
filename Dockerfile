# syntax=docker/dockerfile:1

# Build a static binary; CGO is off, so the runtime image needs no libc.
FROM golang:1.26-alpine AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN --mount=type=cache,target=/go/pkg/mod go mod download
COPY . .
RUN --mount=type=cache,target=/go/pkg/mod --mount=type=cache,target=/root/.cache/go-build \
    CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/rag ./cmd/rag
# Writable runtime folders for the watcher and uploads (INGEST_DIR,
# PROCESSED_DIR, IMAGES_DIR default to these under the working directory).
RUN mkdir -p /out/documents/processed /out/documents/images

# Distroless: no shell or package manager, runs as uid 65532.
FROM gcr.io/distroless/static-debian12:nonroot
WORKDIR /app
COPY --from=build /out/rag /app/rag
COPY corpus/ /app/corpus/
COPY prompts/ /app/prompts/
COPY --from=build --chown=nonroot:nonroot /out/documents /app/documents
ENV HTTP_ADDR=0.0.0.0:8080 \
    SYSTEM_PROMPT_FILE=/app/prompts/system-custom.md
EXPOSE 8080
USER nonroot:nonroot
ENTRYPOINT ["/app/rag", "-serve"]
