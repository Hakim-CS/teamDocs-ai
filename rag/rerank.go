package rag

import (
	"context"
	"fmt"
	"godocs-rag/llm"
	"math/rand/v2"
	"regexp"
	"slices"
	"strconv"
)

const rerankSystemPrompt = `You judge whether a documentation excerpt helps answer a developer's question.

Reply with one integer from 0 to 10:
0 = unrelated, 5 = related but does not answer it, 10 = directly answers it.

Output only the number.`

// Reranker reorders retrieved chunks by a relevance score, one chunk at a
// time. Scoring each chunk alone keeps a small local model on a task it can
// do (one number out); asking it to order twenty passages at once is not.
type Reranker struct {
	score func(ctx context.Context, query, passage string) (float64, error)
}

// NewReranker scores chunks with an LLM on the chat endpoint.
func NewReranker(client *llm.Client) *Reranker {
	return &Reranker{score: func(ctx context.Context, query, passage string) (float64, error) {
		reply, err := client.ChatStream(ctx, []llm.Message{
			{Role: "system", Content: rerankSystemPrompt},
			{Role: "user", Content: "Question: " + query + "\n\nExcerpt:\n" + passage},
		}, nil)
		if err != nil {
			return 0, fmt.Errorf("rerank call: %w", err)
		}
		return parseScore(reply.Content)
	}}
}

// NewShuffleReranker gives every chunk a random score. It is the eval's
// negative control: if the eval cannot tell it from vector order, it cannot
// see a real reranker either.
func NewShuffleReranker(seed uint64) *Reranker {
	rng := rand.New(rand.NewPCG(seed, seed))
	return &Reranker{score: func(context.Context, string, string) (float64, error) {
		return rng.Float64(), nil
	}}
}

// Rerank returns the hits sorted by score, best first. Equal scores keep
// their incoming order, so a reranker with no opinion changes nothing.
func (r *Reranker) Rerank(ctx context.Context, query string, hits []SearchResult) ([]SearchResult, error) {
	scores := make([]float64, len(hits))
	for i, h := range hits {
		s, err := r.score(ctx, query, h.Content)
		if err != nil {
			return nil, err
		}
		scores[i] = s
	}
	idx := make([]int, len(hits))
	for i := range idx {
		idx[i] = i
	}
	slices.SortStableFunc(idx, func(a, b int) int {
		switch {
		case scores[a] > scores[b]:
			return -1
		case scores[a] < scores[b]:
			return 1
		}
		return 0
	})
	out := make([]SearchResult, len(hits))
	for i, j := range idx {
		out[i] = hits[j]
	}
	return out, nil
}

var scoreRE = regexp.MustCompile(`\d+`)

// parseScore reads the first integer in a model reply; models add words
// around the number even when told not to.
func parseScore(reply string) (float64, error) {
	m := scoreRE.FindString(reply)
	if m == "" {
		return 0, fmt.Errorf("no score in reply %q", reply)
	}
	n, err := strconv.Atoi(m)
	if err != nil || n > 10 {
		return 0, fmt.Errorf("score out of range in reply %q", reply)
	}
	return float64(n), nil
}
