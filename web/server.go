package web

import (
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"embed"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/Hakim-CS/go-docs-rag/ingest"
	"github.com/Hakim-CS/go-docs-rag/llm"
	"github.com/Hakim-CS/go-docs-rag/rag"
	"github.com/Hakim-CS/go-docs-rag/vector"
	"html/template"
	"io"
	"io/fs"
	"log"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/go-chi/chi/v5"
	"github.com/go-chi/chi/v5/middleware"
	"github.com/go-chi/httprate"
)

//go:embed templates/*.gohtml
var templatesFS embed.FS

const maxUploadBytes = 10 << 20

// readyTimeout bounds the store ping behind /readyz.
const readyTimeout = 2 * time.Second

type uploadResponse struct {
	Source string `json:"source"`
	Bytes  int    `json:"bytes"`
	Chunks int    `json:"chunks"`
}

type Options struct {
	SystemPromptFile string
	Title            string
	Store            vector.Store
	ProcessedDir     string
	ImagesDir        string
	// HTTPAddr is the listen address. Without an UploadAPIKey, uploads
	// are only accepted when it is a loopback address.
	HTTPAddr string
	// UploadAPIKey, when set, must be sent as "Authorization: Bearer <key>"
	// to the upload and caption routes.
	UploadAPIKey string
	// ChatTimeout bounds one chat request (retrieval and stream); 0 means
	// no limit.
	ChatTimeout time.Duration
	// RateLimitPerMin is the per-IP request budget for the chat and upload
	// routes together; 0 disables the limit.
	RateLimitPerMin int
}

type Server struct {
	client       *llm.Client
	embedder     llm.Embedder
	retriever    *rag.Retriever
	store        vector.Store
	processedDir string
	imagesDir    string
	tpl          *template.Template
	system       string
	title        string
	addr         string
	uploadKey    string
	uploadLocal  bool
	chatTimeout  time.Duration
	ratePerMin   int
}

func New(client *llm.Client, embedder llm.Embedder, retriever *rag.Retriever, opts Options) (*Server, error) {
	tpl, err := template.ParseFS(templatesFS, "templates/*.gohtml")
	if err != nil {
		return nil, fmt.Errorf("parse templates: %w", err)
	}

	title := opts.Title
	if title == "" {
		title = "Go Docs Assistant"
	}

	return &Server{
		client:       client,
		embedder:     embedder,
		retriever:    retriever,
		store:        opts.Store,
		processedDir: opts.ProcessedDir,
		imagesDir:    opts.ImagesDir,
		tpl:          tpl,
		system:       readSystemPrompt(opts.SystemPromptFile),
		title:        title,
		addr:         opts.HTTPAddr,
		uploadKey:    opts.UploadAPIKey,
		uploadLocal:  isLoopbackAddr(opts.HTTPAddr),
		chatTimeout:  opts.ChatTimeout,
		ratePerMin:   opts.RateLimitPerMin,
	}, nil
}

func (s *Server) Routes() http.Handler {
	r := chi.NewRouter()
	r.Use(middleware.Recoverer)
	r.Get("/healthz", s.handleHealth)
	r.Get("/readyz", s.handleReady)
	r.Get("/chat", s.handleChatPage)

	r.Group(func(r chi.Router) {
		if s.ratePerMin > 0 {
			r.Use(limitByClientIP(s.ratePerMin))
		}
		r.With(InjectionDefense).Post("/api/chat/stream", s.handleChatStream)

		r.Group(func(r chi.Router) {
			r.Use(s.requireUploadAuth)
			r.With(InjectionDefense).Post("/api/upload", s.handleUpload)
			if s.imagesDir != "" {
				r.With(InjectionDefense).Post("/api/upload/image", s.handleUploadImage)
			}
			if s.client.HasVision() {
				r.Post("/api/caption", s.handleCaption)
			}
		})
	})

	if s.imagesDir != "" {
		r.Handle("/images/*", http.StripPrefix("/images", noDirListing(http.FileServer(http.Dir(s.imagesDir)))))
	}

	return r
}

// limitByClientIP allows perMin requests per minute per client IP, counted
// across every route it wraps. The key is the TCP peer (RemoteAddr), not
// X-Forwarded-For, which a client can forge. Behind a reverse proxy every
// client would share the proxy's budget.
func limitByClientIP(perMin int) func(http.Handler) http.Handler {
	return httprate.LimitBy(perMin, time.Minute, func(r *http.Request) (string, error) {
		host, _, err := net.SplitHostPort(r.RemoteAddr)
		if err != nil {
			host = r.RemoteAddr
		}
		return httprate.CanonicalizeIP(host), nil
	})
}

// requireUploadAuth guards the routes that write to the index or spend
// model calls on an uploaded file. With a key, the request must carry it
// as a bearer token. Without one, they only work when the server listens
// on loopback, so a public bind never exposes unauthenticated uploads.
func (s *Server) requireUploadAuth(next http.Handler) http.Handler {
	want := sha256.Sum256([]byte(s.uploadKey))
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if s.uploadKey == "" {
			if !s.uploadLocal {
				http.Error(w, "uploads are disabled: set UPLOAD_API_KEY or bind HTTP_ADDR to 127.0.0.1", http.StatusServiceUnavailable)
				return
			}
			next.ServeHTTP(w, r)
			return
		}
		token, ok := strings.CutPrefix(r.Header.Get("Authorization"), "Bearer ")
		// Comparing hashes keeps the comparison constant-time even when
		// the lengths differ.
		got := sha256.Sum256([]byte(token))
		if !ok || subtle.ConstantTimeCompare(got[:], want[:]) != 1 {
			w.Header().Set("WWW-Authenticate", "Bearer")
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		next.ServeHTTP(w, r)
	})
}

// isLoopbackAddr reports whether a listen address only accepts local
// connections. ":8080" and "0.0.0.0:8080" listen on every interface.
func isLoopbackAddr(addr string) bool {
	host, _, err := net.SplitHostPort(addr)
	if err != nil {
		return false
	}
	if host == "localhost" {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

// serverError logs err and sends only msg, so internal details (paths,
// database and upstream errors) stay in the server log.
func serverError(w http.ResponseWriter, r *http.Request, err error, msg string) {
	log.Printf("[web] %s %s: %s: %v", r.Method, r.URL.Path, msg, err)
	http.Error(w, msg, http.StatusInternalServerError)
}

// noDirListing 404s directory paths so the images directory can't be
// enumerated; individual files are still served.
func noDirListing(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/") {
			http.NotFound(w, r)
			return
		}
		next.ServeHTTP(w, r)
	})
}

func (s *Server) handleHealth(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_, _ = io.WriteString(w, `{"status":"ok"}`)
}

func (s *Server) handleReady(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	if s.store == nil {
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = io.WriteString(w, `{"status":"not_ready","reason":"no vector store configured"}`)
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), readyTimeout)
	defer cancel()
	if err := s.store.Ping(ctx); err != nil {
		log.Printf("[web] readiness: vector store ping: %v", err)
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = io.WriteString(w, `{"status":"not_ready","reason":"vector store unreachable"}`)
		return
	}
	w.WriteHeader(http.StatusOK)
	_, _ = io.WriteString(w, `{"status":"ready"}`)
}

type captionResponse struct {
	Description string `json:"description"`
}

func (s *Server) handleCaption(w http.ResponseWriter, r *http.Request) {
	r.Body = http.MaxBytesReader(w, r.Body, maxUploadBytes)
	if err := r.ParseMultipartForm(maxUploadBytes); err != nil {
		rejectBody(w, r, err, "malformed multipart form")
		return
	}

	file, header, err := r.FormFile("image")
	if err != nil {
		http.Error(w, "missing image field", http.StatusBadRequest)
		return
	}
	defer file.Close()

	if !ingest.IsImage(filepath.Base(header.Filename)) {
		http.Error(w, "unsupported image format", http.StatusUnsupportedMediaType)
		return
	}

	content, err := io.ReadAll(file)
	if err != nil {
		rejectBody(w, r, err, "could not read upload")
		return
	}

	mime := header.Header.Get("Content-Type")
	desc, err := s.client.DescribeImage(r.Context(), mime, content)
	if err != nil {
		log.Printf("[web] caption failed for %q: %v", header.Filename, err)
		http.Error(w, "caption failed", http.StatusBadGateway)
		return
	}

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(captionResponse{Description: strings.TrimSpace(desc)})
}

type uploadImageResponse struct {
	Source      string `json:"source"`
	ImagePath   string `json:"image_path"`
	Description string `json:"description"`
	Bytes       int    `json:"bytes"`
	Chunks      int    `json:"chunks"`
}

func (s *Server) handleUploadImage(w http.ResponseWriter, r *http.Request) {
	if s.store == nil {
		http.Error(w, "ingest is not configured (no vector store)", http.StatusServiceUnavailable)
		return
	}

	if s.imagesDir == "" {
		http.Error(w, "image upload not configured", http.StatusServiceUnavailable)
		return
	}

	r.Body = http.MaxBytesReader(w, r.Body, maxUploadBytes)
	if err := r.ParseMultipartForm(maxUploadBytes); err != nil {
		rejectBody(w, r, err, "malformed multipart form")
		return
	}

	description := strings.TrimSpace(r.FormValue("description"))
	if description == "" {
		http.Error(w, "description is required", http.StatusBadRequest)
		return
	}

	file, header, err := r.FormFile("image")
	if err != nil {
		http.Error(w, "missing 'image' field", http.StatusBadRequest)
		return
	}
	defer file.Close()

	original := filepath.Base(header.Filename)
	if !ingest.IsImage(original) {
		http.Error(w, "unsupported image format (allowed: .png, .jpg, .jpeg, .webp, .gif)", http.StatusUnsupportedMediaType)
		return
	}

	content, err := io.ReadAll(file)
	if err != nil {
		rejectBody(w, r, err, "could not read upload")
		return
	}

	saved := fmt.Sprintf("%d-%s", time.Now().UnixNano(), safeFileName(original))

	if err := os.MkdirAll(s.imagesDir, 0o755); err != nil {
		serverError(w, r, err, "could not store image")
		return
	}

	dest := filepath.Join(s.imagesDir, saved)
	if err := os.WriteFile(dest, content, 0o644); err != nil {
		serverError(w, r, err, "could not store image")
		return
	}

	chunks, err := ingest.ProcessImage(r.Context(), saved, description, ingest.Options{}, s.embedder, s.store)
	if err != nil {
		_ = os.Remove(dest)
		serverError(w, r, fmt.Errorf("%s: %w", saved, err), "ingest failed")
		return
	}

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(uploadImageResponse{
		Source:      saved,
		ImagePath:   ingest.ImagePathPrefix + saved,
		Description: description,
		Bytes:       len(content),
		Chunks:      chunks,
	})

}

func safeFileName(name string) string {
	var sb strings.Builder
	for _, r := range name {
		switch {
		case r >= 'a' && r <= 'z',
			r >= 'A' && r <= 'Z',
			r >= '0' && r <= '9',
			r == '.', r == '-', r == '_':
			sb.WriteRune(r)
		default:
			sb.WriteRune('_')
		}
	}
	out := sb.String()
	if out == "" || out == "." || out == ".." {
		return "image"
	}
	return out
}

type chatRequest struct {
	Messages []llm.Message `json:"messages"`
}

func (s *Server) handleUpload(w http.ResponseWriter, r *http.Request) {
	if s.store == nil {
		http.Error(w, "ingest is not configured (no vector store)", http.StatusServiceUnavailable)
		return
	}

	r.Body = http.MaxBytesReader(w, r.Body, maxUploadBytes)

	if err := r.ParseMultipartForm(maxUploadBytes); err != nil {
		rejectBody(w, r, err, "malformed multipart form")
		return
	}

	file, header, err := r.FormFile("file")
	if err != nil {
		http.Error(w, "missing 'file' field", http.StatusBadRequest)
		return
	}
	defer file.Close()

	name := filepath.Base(header.Filename)
	if !ingest.IsSupported(name) {
		http.Error(w, "unsupported format", http.StatusUnsupportedMediaType)
		return
	}

	content, err := io.ReadAll(file)
	if err != nil {
		rejectBody(w, r, err, "could not read upload")
		return
	}

	// Corpus and watched files are stored under their bare file name, so
	// an "upload/" source can never replace one, in the index or in the
	// processed directory.
	source := fmt.Sprintf("upload/%d-%s", time.Now().UnixNano(), safeFileName(name))
	chunks, err := ingest.ProcessContent(r.Context(), source, content, ingest.Options{}, s.embedder, s.store)
	if err != nil {
		serverError(w, r, fmt.Errorf("%s: %w", source, err), "ingest failed")
		return
	}

	if s.processedDir != "" {
		dest := filepath.Join(s.processedDir, filepath.FromSlash(source))
		if err := os.MkdirAll(filepath.Dir(dest), 0o755); err != nil {
			log.Printf("[web] mkdir %s: %v", filepath.Dir(dest), err)
		} else if err := os.WriteFile(dest, content, 0o644); err != nil {
			log.Printf("[web] archive %s: %v", dest, err)
		}
	}

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(uploadResponse{
		Source: source,
		Bytes:  len(content),
		Chunks: chunks,
	})

}

func (s *Server) handleChatStream(w http.ResponseWriter, r *http.Request) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, "streaming unsupported", http.StatusInternalServerError)
		return
	}

	// The handler repeats InjectionDefense's checks so a request that
	// skips the middleware can't skip them: JSON only, at most 1 MB,
	// parsed the same way (json.Unmarshal rejects trailing data).
	if mediaType(r) != "application/json" {
		http.Error(w, "Content-Type must be application/json", http.StatusUnsupportedMediaType)
		return
	}
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxJSONBodyBytes))
	if err != nil {
		rejectBody(w, r, err, "could not read request body")
		return
	}
	var req chatRequest
	if err := json.Unmarshal(body, &req); err != nil {
		rejectBody(w, r, err, "invalid JSON body")
		return
	}

	if err := validateHistory(req.Messages); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}

	history := req.Messages
	if s.system != "" {
		history = append([]llm.Message{{Role: "system", Content: s.system}}, history...)
	}

	ctx := r.Context()
	if s.chatTimeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, s.chatTimeout)
		defer cancel()
	}

	turn := history
	if s.retriever != nil {
		ctxText, err := s.retriever.Retrieve(ctx, history)
		if err != nil {
			log.Printf("[web] retrieval error: %v", err)
		} else {
			turn = rag.WithContext(history, ctxText)
		}
	}

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Accel-Buffering", "no")
	flusher.Flush()

	send := func(event, data string) {
		if event != "" {
			fmt.Fprintf(w, "event: %s\n", event)
		}
		fmt.Fprintf(w, "data: %s\n\n", data)
		flusher.Flush()
	}

	_, err = s.client.ChatStream(ctx, turn, func(delta string) {
		enc, _ := json.Marshal(delta)
		send("delta", string(enc))
	})
	if err != nil {
		log.Printf("[web] chat stream: %v", err)
		msg := "the model request failed"
		if errors.Is(err, context.DeadlineExceeded) {
			msg = "the request timed out"
		}
		enc, _ := json.Marshal(msg)
		send("error", string(enc))
		return
	}
	send("done", `""`)
}

// validateHistory enforces the shape of a client-supplied conversation.
// Only user and assistant turns are accepted: the system prompt is
// server-owned, and a client-sent "system" message would otherwise
// reach the model as a real instruction.
func validateHistory(msgs []llm.Message) error {
	if len(msgs) == 0 {
		return errors.New("messages must not be empty")
	}
	for i, m := range msgs {
		if m.Role != "user" && m.Role != "assistant" {
			return fmt.Errorf("messages[%d]: role must be \"user\" or \"assistant\"", i)
		}
	}
	if msgs[len(msgs)-1].Role != "user" {
		return errors.New("last message must be from user")
	}
	return nil
}

// pageCanUpload reports whether the chat page's upload buttons would
// work. The page never sends UPLOAD_API_KEY, so with a key set, or on a
// non-loopback bind without one, every upload from it would fail.
func (s *Server) pageCanUpload() bool {
	return s.store != nil && s.uploadKey == "" && s.uploadLocal
}

func (s *Server) handleChatPage(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	upload := s.pageCanUpload()
	images := upload && s.imagesDir != ""
	if err := s.tpl.ExecuteTemplate(w, "chat.gohtml", map[string]any{
		"Title":              s.title,
		"UploadEnabled":      upload,
		"ImageUploadEnabled": images,
		"CaptionEnabled":     images && s.client.HasVision(),
	}); err != nil {
		log.Printf("[web] template error:  %v", err)
	}
}

// Run serves on Options.HTTPAddr until ctx is cancelled. The address
// comes from Options, not a parameter, because the upload guard decides
// from it whether uploads without a key are safe.
func (s *Server) Run(ctx context.Context) error {
	srv := newHTTPServer(s.addr, s.Routes())

	// Buffered so the goroutine can always deliver and exit, whichever
	// select branch runs.
	errCh := make(chan error, 1)
	go func() { errCh <- srv.ListenAndServe() }()

	select {
	case <-ctx.Done():
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		return srv.Shutdown(shutdownCtx)
	case err := <-errCh:
		return err
	}
}

// newHTTPServer sets no WriteTimeout: it would cut off long SSE answers.
// ChatTimeout bounds those instead.
func newHTTPServer(addr string, h http.Handler) *http.Server {
	return &http.Server{
		Addr:              addr,
		Handler:           h,
		ReadHeaderTimeout: 5 * time.Second,
		IdleTimeout:       120 * time.Second,
	}
}

func readSystemPrompt(path string) string {
	if path == "" {
		return ""
	}

	data, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return ""
	}

	return strings.TrimSpace(string(data))
}
