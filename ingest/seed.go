package ingest

import (
	"context"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/Hakim-CS/go-docs-rag/llm"
	"github.com/Hakim-CS/go-docs-rag/vector"
)

// Seed indexes every supported file directly in dir (not in subfolders)
// and leaves the files in place, unlike Watch. A file is skipped when the
// store already holds it with the same embedding scheme and content hash,
// so a restart only embeds what changed. Sources are base names, as in
// Watch and the eval. A file that fails is logged and skipped; Seed
// returns an error only if it cannot list dir or read the store.
func Seed(ctx context.Context, dir string, embedder llm.Embedder, store vector.Store, logger *log.Logger) error {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return fmt.Errorf("read seed dir: %w", err)
	}
	have, err := store.SourceVersions(ctx)
	if err != nil {
		return fmt.Errorf("read indexed sources: %w", err)
	}

	start := time.Now()
	var indexed, unchanged, failed int
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || strings.HasPrefix(name, ".") || !IsSupported(name) {
			continue
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		raw, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			logger.Printf("seed %s: %v", name, err)
			failed++
			continue
		}
		want := vector.SourceVersion{EmbedScheme: embedder.Scheme(), ContentSHA256: contentHash(string(raw))}
		if v, ok := have[name]; ok && v == want {
			unchanged++
			continue
		}
		if _, err := ProcessContent(ctx, name, raw, Options{}, embedder, store); err != nil {
			logger.Printf("seed %s: %v", name, err)
			failed++
			continue
		}
		indexed++
	}
	logger.Printf("seeded %s: %d indexed, %d unchanged, %d failed (%s)",
		dir, indexed, unchanged, failed, time.Since(start).Round(time.Millisecond))
	return nil
}
