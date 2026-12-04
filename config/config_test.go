package config

import (
	"testing"
	"time"
)

func TestLoadAppliesSafeDefaults(t *testing.T) {
	for _, k := range []string{"OPENAI_BASE_URL", "OPENAI_MODEL", "EMBEDDING_MODEL", "EMBEDDING_DIM",
		"UPLOAD_API_KEY", "CHAT_TIMEOUT", "RATE_LIMIT_PER_MIN"} {
		t.Setenv(k, "")
	}
	c := Load()
	if c.HTTPAddr != "127.0.0.1:8080" {
		t.Fatalf("HTTPAddr = %q", c.HTTPAddr)
	}
	if c.EmbeddingDim != 768 {
		t.Fatalf("EmbeddingDim = %d", c.EmbeddingDim)
	}
	if c.UploadAPIKey != "" || c.ChatTimeout != 120*time.Second || c.RateLimitPerMin != 30 {
		t.Fatalf("UploadAPIKey = %q, ChatTimeout = %v, RateLimitPerMin = %d", c.UploadAPIKey, c.ChatTimeout, c.RateLimitPerMin)
	}
	if err := c.Validate(); err != nil {
		t.Fatalf("default config invalid: %v", err)
	}
}

func TestLoadReadsServerLimits(t *testing.T) {
	t.Setenv("UPLOAD_API_KEY", "s3cret")
	t.Setenv("CHAT_TIMEOUT", "45s")
	t.Setenv("RATE_LIMIT_PER_MIN", "5")
	c := Load()
	if c.UploadAPIKey != "s3cret" || c.ChatTimeout != 45*time.Second || c.RateLimitPerMin != 5 {
		t.Fatalf("UploadAPIKey = %q, ChatTimeout = %v, RateLimitPerMin = %d", c.UploadAPIKey, c.ChatTimeout, c.RateLimitPerMin)
	}
}

func TestValidateRejectsNonPositiveLimits(t *testing.T) {
	base := Config{BaseURL: "http://localhost", Model: "model", EmbeddingDim: 3, EmbeddingModel: "embed",
		HTTPAddr: ":8080", IngestDir: "in", ProcessedDir: "out", ChatTimeout: time.Minute, RateLimitPerMin: 30, Mode: ModeREPL}
	if err := base.Validate(); err != nil {
		t.Fatalf("valid config rejected: %v", err)
	}
	noTimeout, noLimit := base, base
	noTimeout.ChatTimeout = 0
	noLimit.RateLimitPerMin = 0
	for name, c := range map[string]Config{"CHAT_TIMEOUT": noTimeout, "RATE_LIMIT_PER_MIN": noLimit} {
		if err := c.Validate(); err == nil {
			t.Errorf("%s = 0 accepted", name)
		}
	}
}

func TestValidateRejectsSameDirectories(t *testing.T) {
	c := Config{BaseURL: "http://localhost", Model: "model", EmbeddingDim: 3, EmbeddingModel: "embed", HTTPAddr: ":8080", IngestDir: "docs", ProcessedDir: "docs", ChatTimeout: time.Minute, RateLimitPerMin: 30, Mode: ModeREPL}
	if err := c.Validate(); err == nil {
		t.Fatal("expected same-directory validation error")
	}
}

func TestLoadReadsMode(t *testing.T) {
	t.Setenv("RAG_MODE", "")
	if c := Load(); c.Mode != ModeREPL {
		t.Fatalf("default Mode = %q, want %q", c.Mode, ModeREPL)
	}
	t.Setenv("RAG_MODE", "serve")
	if c := Load(); c.Mode != ModeServe {
		t.Fatalf("Mode = %q, want %q", c.Mode, ModeServe)
	}
}

// A typo must not silently start the REPL: in a container stdin is empty,
// so the REPL would exit at once and take the server with it.
func TestValidateRejectsUnknownMode(t *testing.T) {
	c := Config{BaseURL: "http://localhost", Model: "model", EmbeddingDim: 3, EmbeddingModel: "embed",
		HTTPAddr: ":8080", IngestDir: "in", ProcessedDir: "out", ChatTimeout: time.Minute, RateLimitPerMin: 30,
		Mode: "server"}
	if err := c.Validate(); err == nil {
		t.Fatal(`RAG_MODE "server" accepted`)
	}
}

func TestLoadReadsSeedDir(t *testing.T) {
	t.Setenv("SEED_DIR", "")
	if c := Load(); c.SeedDir != "" {
		t.Fatalf("default SeedDir = %q, want empty (off)", c.SeedDir)
	}
	t.Setenv("SEED_DIR", "./corpus")
	if c := Load(); c.SeedDir != "./corpus" {
		t.Fatalf("SeedDir = %q", c.SeedDir)
	}
}

// The watcher moves files out of INGEST_DIR, so seeding the same folder
// would race it for every file.
func TestValidateRejectsSeedDirEqualToIngestDir(t *testing.T) {
	c := Config{BaseURL: "http://localhost", Model: "model", EmbeddingDim: 3, EmbeddingModel: "embed",
		HTTPAddr: ":8080", IngestDir: "./docs", ProcessedDir: "out", ChatTimeout: time.Minute, RateLimitPerMin: 30,
		Mode: ModeREPL, SeedDir: "docs/"}
	if err := c.Validate(); err == nil {
		t.Fatal("SEED_DIR equal to INGEST_DIR accepted")
	}
}
