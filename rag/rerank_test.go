package rag

import (
	"context"
	"github.com/Hakim-CS/go-docs-rag/llm"
	"github.com/Hakim-CS/go-docs-rag/vector"
	"slices"
	"testing"
)

// askedStore records how many hits Search asked the store for.
type askedStore struct {
	stubStore
	asked *int
}

func (s askedStore) Query(ctx context.Context, v []float32, k int) ([]vector.Result, error) {
	*s.asked = k
	return s.stubStore.Query(ctx, v, k)
}

func scoreByID(scores map[string]float64, calls *int) *Reranker {
	return &Reranker{score: func(_ context.Context, _, passage string) (float64, error) {
		*calls++
		return scores[passage], nil
	}}
}

func searchIDs(t *testing.T, r *Retriever) []string {
	t.Helper()
	got, err := r.Search(context.Background(), []llm.Message{{Role: "user", Content: "q"}})
	if err != nil {
		t.Fatal(err)
	}
	var ids []string
	for _, h := range got {
		ids = append(ids, h.ChunkID)
	}
	return ids
}

func hitWithContent(id string, score float32) vector.Result {
	return vector.Result{Document: vector.Document{ID: id, Content: id}, Score: score}
}

// The reranker sees the wider candidate list and may promote a hit from
// beyond TopK; Search then keeps only TopK.
func TestSearchRerankPromotesDeepHits(t *testing.T) {
	hits := []vector.Result{
		hitWithContent("a", 0.9), hitWithContent("b", 0.8), hitWithContent("c", 0.7),
		hitWithContent("d", 0.6), hitWithContent("e", 0.5),
	}
	var asked, calls int
	r := New(stubEmbedder{}, askedStore{stubStore{hits: hits}, &asked}, Options{
		TopK: 2, Candidates: 5, Reranker: scoreByID(map[string]float64{"e": 9, "b": 5}, &calls),
	})
	if got := searchIDs(t, r); !slices.Equal(got, []string{"e", "b"}) {
		t.Fatalf("got %q, want [e b]", got)
	}
	if asked != 5 || calls != 5 {
		t.Fatalf("store asked for %d hits and %d scored, want 5 and 5", asked, calls)
	}
}

// Equal scores keep the vector order, so a reranker that knows nothing
// cannot make the ranking worse than the embedding alone.
func TestSearchRerankTiesKeepVectorOrder(t *testing.T) {
	hits := []vector.Result{hitWithContent("a", 0.9), hitWithContent("b", 0.8), hitWithContent("c", 0.7)}
	var calls int
	r := New(stubEmbedder{}, stubStore{hits: hits}, Options{TopK: 3, Candidates: 3, Reranker: scoreByID(nil, &calls)})
	if got := searchIDs(t, r); !slices.Equal(got, []string{"a", "b", "c"}) {
		t.Fatalf("got %q, want [a b c]", got)
	}
}

// The floor is a statement about cosine similarity of the best hit. The
// reranker must neither rescue a question the floor refuses nor be paid
// for it.
func TestSearchRerankDoesNotRescueRefusedQuestion(t *testing.T) {
	var calls int
	r := New(stubEmbedder{}, stubStore{hits: []vector.Result{hitWithContent("a", 0.4)}}, Options{
		MinScore: 0.6, Reranker: scoreByID(map[string]float64{"a": 10}, &calls),
	})
	if got := searchIDs(t, r); got != nil || calls != 0 {
		t.Fatalf("got %q after %d scores, want nothing and no scoring", got, calls)
	}
}

// Without a reranker the store is asked for TopK hits, as before.
func TestSearchWithoutRerankerAsksForTopK(t *testing.T) {
	var asked int
	r := New(stubEmbedder{}, askedStore{stubStore{hits: []vector.Result{hit("a", 0.9)}}, &asked}, Options{TopK: 3})
	searchIDs(t, r)
	if asked != 3 {
		t.Fatalf("asked for %d hits, want 3", asked)
	}
}

func TestParseScore(t *testing.T) {
	for _, tc := range []struct {
		reply string
		want  float64
		ok    bool
	}{
		{"7", 7, true},
		{" 10\n", 10, true},
		{"Score: 8/10", 8, true},
		{"0. Unrelated.", 0, true},
		{"11", 0, false},
		{"no idea", 0, false},
		{"", 0, false},
	} {
		got, err := parseScore(tc.reply)
		if (err == nil) != tc.ok || got != tc.want {
			t.Errorf("parseScore(%q) = %v, %v; want %v ok=%v", tc.reply, got, err, tc.want, tc.ok)
		}
	}
}

// A small model sometimes replies with nothing. One such reply must not
// abort the search: it is retried once, then the passage ranks as
// unrelated and is counted.
func TestRerankSurvivesUnparseableReply(t *testing.T) {
	calls := map[string]int{}
	rr := &Reranker{score: func(_ context.Context, _, passage string) (float64, error) {
		calls[passage]++
		switch {
		case passage == "never", passage == "once" && calls[passage] == 1:
			return parseScore("")
		}
		return 5, nil
	}}
	got, err := rr.Rerank(context.Background(), "q", []SearchResult{{Content: "never"}, {Content: "once"}})
	if err != nil {
		t.Fatal(err)
	}
	if got[0].Content != "once" || calls["once"] != 2 || calls["never"] != 2 || rr.Unscored() != 1 {
		t.Fatalf("first %q, calls %v, unscored %d", got[0].Content, calls, rr.Unscored())
	}
}
