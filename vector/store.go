// Package vector defines the storage contract for embedded chunks.
// Backends live in subpackages (pgvector) so callers depend only on
// the interface.
package vector

import "context"

// Document is one embedded chunk of a source file.
type Document struct {
	// ID is stable per chunk: "<source>#<chunk-index>".
	ID      string
	Content string
	// Metadata is round-tripped verbatim. Keys used today: source,
	// chunk_index, chunks, ingested_at, embed_scheme, content_sha256, and
	// for images type/image_path.
	Metadata  map[string]string
	Embedding []float32
}

// Result is one similarity-search hit. Score is cosine similarity;
// higher is more similar.
type Result struct {
	Document
	Score float32
}

// SourceVersion is how a source's chunks were made: the embedding scheme
// and the SHA-256 of the indexed text (metadata embed_scheme and
// content_sha256).
type SourceVersion struct {
	EmbedScheme   string
	ContentSHA256 string
}

type Store interface {
	// ReplaceSource atomically swaps every chunk whose "source"
	// metadata equals source for docs. Readers see either the old
	// chunks or the new ones, never neither. An empty docs deletes
	// the source.
	ReplaceSource(ctx context.Context, source string, docs []Document) error

	// Query returns the topK documents nearest to embedding.
	Query(ctx context.Context, embedding []float32, topK int) ([]Result, error)

	// SourceVersions returns the version of every stored source. A source
	// whose chunks disagree is left out, so callers index it again.
	SourceVersions(ctx context.Context) (map[string]SourceVersion, error)

	// Ping checks that the backend is reachable now (used by /readyz).
	Ping(ctx context.Context) error

	Close() error
}
