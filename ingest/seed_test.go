package ingest

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io"
	"log"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/Hakim-CS/go-docs-rag/vector"
)

// countingEmbedder counts the texts it embeds and fails on any text that
// contains "FAIL".
type countingEmbedder struct {
	scheme string
	mu     sync.Mutex
	texts  int
}

func (e *countingEmbedder) EmbedDocuments(_ context.Context, texts []string) ([][]float32, error) {
	for _, t := range texts {
		if strings.Contains(t, "FAIL") {
			return nil, errors.New("embedding failed")
		}
	}
	e.mu.Lock()
	e.texts += len(texts)
	e.mu.Unlock()
	return make([][]float32, len(texts)), nil
}
func (e *countingEmbedder) EmbedQuery(context.Context, string) ([]float32, error) { return nil, nil }
func (e *countingEmbedder) Scheme() string                                        { return e.scheme }

// memStore keeps documents by source and derives SourceVersions from
// their metadata, as the Postgres store does.
type memStore struct {
	recordingStore
	sources  map[string][]vector.Document
	replaced int
}

func newMemStore() *memStore { return &memStore{sources: map[string][]vector.Document{}} }

func (s *memStore) ReplaceSource(_ context.Context, source string, docs []vector.Document) error {
	s.sources[source] = docs
	s.replaced++
	return nil
}

func (s *memStore) SourceVersions(context.Context) (map[string]vector.SourceVersion, error) {
	out := map[string]vector.SourceVersion{}
	for src, docs := range s.sources {
		m := docs[0].Metadata
		out[src] = vector.SourceVersion{EmbedScheme: m["embed_scheme"], ContentSHA256: m["content_sha256"]}
	}
	return out, nil
}

var quiet = log.New(io.Discard, "", 0)

func writeFiles(t *testing.T, dir string, files map[string]string) {
	t.Helper()
	for name, content := range files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

// Supported files are indexed under their base name, as the eval and the
// watcher name them, and stay where they are. Hidden, unsupported and
// nested files are ignored.
func TestSeedIndexesSupportedFilesInPlace(t *testing.T) {
	dir := t.TempDir()
	writeFiles(t, dir, map[string]string{"a.txt": "alpha", "b.md": "beta", ".hidden.txt": "x", "c.pdf": "x"})
	if err := os.Mkdir(filepath.Join(dir, "sub"), 0o755); err != nil {
		t.Fatal(err)
	}
	writeFiles(t, filepath.Join(dir, "sub"), map[string]string{"d.txt": "delta"})

	store := newMemStore()
	if err := Seed(context.Background(), dir, &countingEmbedder{scheme: "m"}, store, quiet); err != nil {
		t.Fatal(err)
	}
	if got := slices.Sorted(maps.Keys(store.sources)); !slices.Equal(got, []string{"a.txt", "b.md"}) {
		t.Fatalf("indexed %v, want [a.txt b.md]", got)
	}
	for _, name := range []string{"a.txt", "b.md"} {
		if _, err := os.Stat(filepath.Join(dir, name)); err != nil {
			t.Errorf("%s was moved or removed: %v", name, err)
		}
	}
}

// A restart with the same files and the same embedding scheme embeds
// nothing.
func TestSeedSkipsUnchangedFiles(t *testing.T) {
	dir := t.TempDir()
	writeFiles(t, dir, map[string]string{"a.txt": "alpha", "b.txt": "beta"})
	store, emb := newMemStore(), &countingEmbedder{scheme: "m"}
	if err := Seed(context.Background(), dir, emb, store, quiet); err != nil {
		t.Fatal(err)
	}
	embedded, replaced := emb.texts, store.replaced

	if err := Seed(context.Background(), dir, emb, store, quiet); err != nil {
		t.Fatal(err)
	}
	if emb.texts != embedded || store.replaced != replaced {
		t.Fatalf("second seed embedded %d texts and replaced %d sources, want 0 and 0",
			emb.texts-embedded, store.replaced-replaced)
	}
}

// A file whose content changed is indexed again, so a regenerated corpus
// does not keep serving the old chunks.
func TestSeedReindexesChangedContent(t *testing.T) {
	dir := t.TempDir()
	writeFiles(t, dir, map[string]string{"a.txt": "alpha", "b.txt": "beta"})
	store := newMemStore()
	if err := Seed(context.Background(), dir, &countingEmbedder{scheme: "m"}, store, quiet); err != nil {
		t.Fatal(err)
	}

	writeFiles(t, dir, map[string]string{"a.txt": "alpha, revised"})
	store.replaced = 0
	if err := Seed(context.Background(), dir, &countingEmbedder{scheme: "m"}, store, quiet); err != nil {
		t.Fatal(err)
	}
	if store.replaced != 1 || store.sources["a.txt"][0].Content != "alpha, revised" {
		t.Fatalf("replaced %d sources, a.txt = %q; want only a.txt, revised", store.replaced, store.sources["a.txt"][0].Content)
	}
}

// Chunks embedded with another model or prefix are indexed again: mixing
// schemes in one index silently degrades retrieval.
func TestSeedReindexesOtherEmbedScheme(t *testing.T) {
	dir := t.TempDir()
	writeFiles(t, dir, map[string]string{"a.txt": "alpha"})
	store := newMemStore()
	if err := Seed(context.Background(), dir, &countingEmbedder{scheme: "old"}, store, quiet); err != nil {
		t.Fatal(err)
	}
	if err := Seed(context.Background(), dir, &countingEmbedder{scheme: "new"}, store, quiet); err != nil {
		t.Fatal(err)
	}
	if got := store.sources["a.txt"][0].Metadata["embed_scheme"]; got != "new" {
		t.Fatalf("embed_scheme = %q, want %q", got, "new")
	}
}

// One file that fails to index does not stop the others.
func TestSeedContinuesAfterAFailedFile(t *testing.T) {
	dir := t.TempDir()
	writeFiles(t, dir, map[string]string{"a.txt": "alpha", "b.txt": "FAIL", "c.txt": "gamma"})
	store := newMemStore()
	if err := Seed(context.Background(), dir, &countingEmbedder{scheme: "m"}, store, quiet); err != nil {
		t.Fatal(err)
	}
	if got := slices.Sorted(maps.Keys(store.sources)); !slices.Equal(got, []string{"a.txt", "c.txt"}) {
		t.Fatalf("indexed %v, want [a.txt c.txt]", got)
	}
}

// Every chunk records a hash of the indexed text; Seed compares it with
// the file on disk.
func TestIndexRecordsContentHash(t *testing.T) {
	store := &recordingStore{}
	if _, err := ProcessContent(context.Background(), "a.txt", []byte("hello"), Options{}, fakeEmbedder{"m"}, store); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256([]byte("hello"))
	if got := store.docs[0].Metadata["content_sha256"]; got != hex.EncodeToString(sum[:]) {
		t.Fatalf("content_sha256 = %q, want sha256 of the text", got)
	}
}
