package app

import (
	"context"
	"net"
	"net/http"
	"testing"
	"time"

	"github.com/Hakim-CS/go-docs-rag/config"
)

func serveConfig(t *testing.T, addr string) config.Config {
	dir := t.TempDir()
	return config.Config{
		BaseURL: "http://127.0.0.1:1/v1", Model: "m", EmbeddingModel: "e", EmbeddingDim: 3,
		IngestDir: dir + "/in", ProcessedDir: dir + "/out", HTTPAddr: addr,
		ChatTimeout: time.Minute, RateLimitPerMin: 30, Mode: config.ModeServe,
	}
}

// freeAddr returns a loopback address with a port that was free a moment ago.
func freeAddr(t *testing.T) string {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := l.Addr().String()
	l.Close()
	return addr
}

// Serve mode runs the web server in the foreground, without the REPL,
// until the context is cancelled, and then returns cleanly.
func TestServeRunsUntilCancelled(t *testing.T) {
	addr := freeAddr(t)
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- Run(ctx, serveConfig(t, addr)) }()

	deadline := time.Now().Add(5 * time.Second)
	for {
		resp, err := http.Get("http://" + addr + "/healthz")
		if err == nil {
			resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("/healthz = %d", resp.StatusCode)
			}
			break
		}
		select {
		case err := <-done:
			t.Fatalf("Run returned before cancel: %v", err)
		default:
		}
		if time.Now().After(deadline) {
			t.Fatalf("server never came up: %v", err)
		}
		time.Sleep(20 * time.Millisecond)
	}

	cancel()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("Run = %v, want nil after cancel", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("Run did not return after cancel")
	}
}

// In serve mode the server is the whole process: if it cannot listen,
// Run must fail instead of idling with nothing to serve.
func TestServeFailsWhenAddressInUse(t *testing.T) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()

	done := make(chan error, 1)
	go func() { done <- Run(context.Background(), serveConfig(t, l.Addr().String())) }()
	select {
	case err := <-done:
		if err == nil {
			t.Fatal("Run = nil, want a listen error")
		}
	case <-time.After(10 * time.Second):
		t.Fatal("Run kept running although the address was taken")
	}
}
