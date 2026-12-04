// Package config loads runtime configuration from environment
// variables, with a .env file in the working directory as a fallback
// (real environment variables win).
package config

import (
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/joho/godotenv"
)

type Config struct {
	// BaseURL, APIKey and Model address any OpenAI-compatible chat
	// endpoint (OpenAI, Ollama at :11434/v1, LM Studio, vLLM, ...).
	BaseURL string
	APIKey  string
	Model   string

	// SystemPromptFile is optional; a missing file means no system prompt.
	SystemPromptFile string

	// DatabaseURL is the Postgres DSN. Empty disables retrieval; chat
	// still works.
	DatabaseURL string

	// EmbeddingDim must match EmbeddingModel (nomic-embed-text: 768,
	// text-embedding-3-small: 1536). It is fixed into the column type on
	// first migration; changing it means recreating the table.
	EmbeddingDim int

	// EmbeddingBaseURL/APIKey let embeddings use a different endpoint
	// than chat. When the URL is empty both fall back to the chat ones.
	EmbeddingBaseURL string
	EmbeddingAPIKey  string
	EmbeddingModel   string

	// EmbeddingQueryPrefix and EmbeddingDocumentPrefix are prepended to
	// text before embedding (stored text is unchanged). nomic-embed-text
	// was trained with "search_query: " / "search_document: ", but on this
	// corpus they gave no significant gain (see README), so the default is
	// none. Re-test with cmd/eval -compare after retrieval changes.
	EmbeddingQueryPrefix    string
	EmbeddingDocumentPrefix string

	// MinScore is the cosine-similarity floor on a question's best chunk;
	// see rag.Options.MinScore. Tuned with cmd/eval.
	MinScore float64

	IngestDir    string
	ProcessedDir string
	HTTPAddr     string
	ImageDir     string
	VisionModel  string

	// SeedDir, when set, is indexed at startup without moving its files;
	// unchanged files are skipped (see ingest.Seed). Empty disables it.
	SeedDir string

	// UploadAPIKey, when set, is required as "Authorization: Bearer <key>"
	// on the upload and caption routes. When empty those routes only work
	// if HTTPAddr is a loopback address.
	UploadAPIKey string
	// ChatTimeout bounds one chat request: retrieval plus the whole stream.
	ChatTimeout time.Duration
	// RateLimitPerMin is the request budget per client IP per minute,
	// shared by the chat and upload routes.
	RateLimitPerMin int

	// Mode is ModeREPL (terminal chat in the foreground) or ModeServe
	// (web server and watcher only, for containers without a TTY).
	Mode string
}

// Run modes for cmd/rag, set by RAG_MODE or the -serve flag.
const (
	ModeREPL  = "repl"
	ModeServe = "serve"
)

// DefaultMinScore was chosen from the eval run recorded in
// eval/baseline.json (nomic-embed-text over corpus/).
const DefaultMinScore = 0.55

// Validate checks settings that would otherwise fail later at runtime.
// No API key is required: local servers accept a placeholder.
func (c Config) Validate() error {
	switch {
	case strings.TrimSpace(c.BaseURL) == "":
		return errors.New("OPENAI_BASE_URL must not be empty")
	case strings.TrimSpace(c.Model) == "":
		return errors.New("OPENAI_MODEL must not be empty")
	case c.EmbeddingDim <= 0:
		return errors.New("EMBEDDING_DIM must be greater than zero")
	case c.EmbeddingModel == "":
		return errors.New("EMBEDDING_MODEL must not be empty")
	case c.MinScore < 0 || c.MinScore >= 1:
		return errors.New("RETRIEVAL_MIN_SCORE must be in [0, 1)")
	case c.HTTPAddr == "":
		return errors.New("HTTP_ADDR must not be empty")
	case c.IngestDir == c.ProcessedDir:
		return errors.New("INGEST_DIR and PROCESSED_DIR must differ")
	case c.SeedDir != "" && filepath.Clean(c.SeedDir) == filepath.Clean(c.IngestDir):
		return errors.New("SEED_DIR and INGEST_DIR must differ: the watcher moves files out of INGEST_DIR")
	case c.ChatTimeout <= 0:
		return errors.New("CHAT_TIMEOUT must be a positive duration, e.g. 120s")
	case c.RateLimitPerMin <= 0:
		return errors.New("RATE_LIMIT_PER_MIN must be greater than zero")
	case c.Mode != ModeREPL && c.Mode != ModeServe:
		return errors.New(`RAG_MODE must be "repl" or "serve"`)
	}
	return nil
}

// Load reads the environment (after .env, if present) and applies
// defaults for unset values.
func Load() Config {
	_ = godotenv.Load() // a missing .env is fine

	cfg := Config{
		BaseURL:                 envOr("OPENAI_BASE_URL", "https://api.openai.com/v1"),
		APIKey:                  os.Getenv("OPENAI_API_KEY"),
		Model:                   envOr("OPENAI_MODEL", "gpt-4o-mini"),
		SystemPromptFile:        os.Getenv("SYSTEM_PROMPT_FILE"),
		DatabaseURL:             os.Getenv("DATABASE_URL"),
		EmbeddingDim:            atoiOr(os.Getenv("EMBEDDING_DIM"), 768),
		EmbeddingBaseURL:        os.Getenv("EMBEDDING_BASE_URL"),
		EmbeddingAPIKey:         os.Getenv("EMBEDDING_API_KEY"),
		EmbeddingModel:          envOr("EMBEDDING_MODEL", "nomic-embed-text"),
		EmbeddingQueryPrefix:    os.Getenv("EMBEDDING_QUERY_PREFIX"),
		EmbeddingDocumentPrefix: os.Getenv("EMBEDDING_DOCUMENT_PREFIX"),
		MinScore:                floatOr(os.Getenv("RETRIEVAL_MIN_SCORE"), DefaultMinScore),
		IngestDir:               envOr("INGEST_DIR", "./documents"),
		ProcessedDir:            envOr("PROCESSED_DIR", "./documents/processed"),
		SeedDir:                 os.Getenv("SEED_DIR"),
		HTTPAddr:                envOr("HTTP_ADDR", "127.0.0.1:8080"),
		ImageDir:                envOr("IMAGES_DIR", "./documents/images"),
		VisionModel:             os.Getenv("VISION_MODEL"),
		UploadAPIKey:            os.Getenv("UPLOAD_API_KEY"),
		ChatTimeout:             durationOr(os.Getenv("CHAT_TIMEOUT"), 120*time.Second),
		RateLimitPerMin:         atoiOr(os.Getenv("RATE_LIMIT_PER_MIN"), 30),
		Mode:                    envOr("RAG_MODE", ModeREPL),
	}

	// Reuse the chat endpoint for embeddings unless one is set. The chat
	// key is only borrowed in that case: sending it to a different host
	// would leak it.
	if cfg.EmbeddingBaseURL == "" {
		cfg.EmbeddingBaseURL = cfg.BaseURL
		if cfg.EmbeddingAPIKey == "" {
			cfg.EmbeddingAPIKey = cfg.APIKey
		}
	}
	return cfg
}

func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

// atoiOr parses s, returning fallback when s is empty or invalid.
func atoiOr(s string, fallback int) int {
	n, err := strconv.Atoi(s)
	if err != nil {
		return fallback
	}
	return n
}

func floatOr(s string, fallback float64) float64 {
	f, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return fallback
	}
	return f
}

// durationOr parses s as a Go duration ("90s", "2m"), returning fallback
// when s is empty or invalid.
func durationOr(s string, fallback time.Duration) time.Duration {
	d, err := time.ParseDuration(s)
	if err != nil {
		return fallback
	}
	return d
}
