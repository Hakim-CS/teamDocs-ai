package rag

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/Hakim-CS/go-docs-rag/config"
	"github.com/Hakim-CS/go-docs-rag/llm"
)

// A rewriter model that never answers must not hold up retrieval: after
// the rewrite timeout the query falls back to the last user message.
func TestRewriteTimeoutFallsBackToLastUserMessage(t *testing.T) {
	release := make(chan struct{})
	model := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
		select {
		case <-r.Context().Done():
		case <-release:
		}
	}))
	defer model.Close()
	defer close(release) // runs first, so Close never waits on the handler

	rw := NewRewriter(llm.New(config.Config{BaseURL: model.URL, APIKey: "test", Model: "m"}))
	rw.timeout = 50 * time.Millisecond
	r := New(stubEmbedder{}, stubStore{}, Options{Rewriter: rw})

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	history := []llm.Message{
		{Role: "user", Content: "what is sync.Once"},
		{Role: "assistant", Content: "It runs a function once."},
		{Role: "user", Content: "is it safe for concurrent use"},
	}
	start := time.Now()
	got := r.buildQuery(ctx, history)
	if elapsed := time.Since(start); elapsed > 2*time.Second {
		t.Fatalf("buildQuery took %v, want the rewrite cut off after 50ms", elapsed)
	}
	if got != "is it safe for concurrent use" {
		t.Fatalf("query = %q, want the last user message", got)
	}
}
