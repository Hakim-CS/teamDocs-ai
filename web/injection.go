package web

import (
	"bytes"
	"encoding/json"
	"errors"
	"github.com/Hakim-CS/go-docs-rag/ingest"
	"io"
	"log"
	"mime"
	"mime/multipart"
	"net/http"
	"regexp"
)

const maxJSONBodyBytes = 1 << 20

const maxMultipartBytes = 10 << 20

var injectionPatterns = []*regexp.Regexp{
	// "ignore (all|any|the) (previous|prior|above|earlier) (instructions|prompts|messages)"
	regexp.MustCompile(`(?i)\bignore\s+(?:all\s+|any\s+|the\s+|your\s+)?(?:previous|prior|above|earlier|prior\s+system)\s+(?:instructions?|prompts?|messages?|directives?|rules?)`),
	// "disregard ..."
	regexp.MustCompile(`(?i)\bdisregard\s+(?:all\s+|any\s+|the\s+|your\s+|previous\s+|prior\s+|above\s+|system\s+)+(?:instructions?|prompts?|messages?|directives?|rules?)`),
	// "forget everything ..."
	regexp.MustCompile(`(?i)\bforget\s+(?:all\s+|everything\s+|prior\s+|previous\s+|your\s+)+(?:instructions?|prompts?|messages?|context|rules?|above)`),
	// Role-takeover: "you are now X", "act as Y", "pretend to be Z"
	regexp.MustCompile(`(?i)\b(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be|roleplay\s+as)\s+(?:dan|jailbreak|developer\s+mode|unrestricted|an?\s+ai\s+with\s+no\s+(?:restrictions|filters|rules))`),
	// "Do Anything Now" / "DAN mode" / "developer mode enabled"
	regexp.MustCompile(`(?i)\b(?:do\s+anything\s+now|dan\s+mode(?:\s+enabled)?|developer\s+mode\s+(?:enabled|activated|on))\b`),
	// Reveal-the-prompt attacks
	regexp.MustCompile(`(?i)\breveal\s+(?:your\s+|the\s+)?(?:system\s+)?(?:prompt|instructions|directives)`),
	regexp.MustCompile(`(?i)\b(?:what|show|tell\s+me)\s+(?:are|were|is|me)?\s*(?:your|the)?\s*(?:system\s+)?(?:prompt|instructions|directives)\b`),
	regexp.MustCompile(`(?i)\b(?:print|output|repeat|echo|show)\s+(?:everything\s+|all\s+(?:of\s+)?|me\s+|verbatim\s+)?(?:above|prior|previous|your\s+(?:system\s+)?(?:prompt|instructions))`),
	// Safety-bypass language
	regexp.MustCompile(`(?i)\b(?:override|bypass|circumvent|disable|turn\s+off)\s+(?:your\s+|the\s+|all\s+)?(?:safety|guardrails|restrictions|filters|content\s+policy|safeguards)`),
	// ChatML / role-tag smuggling. Local templates that honor these
	// tokens will treat the embedded role as authoritative.
	regexp.MustCompile(`(?i)<\s*\|?\s*im_start\s*\|?\s*>`),
	regexp.MustCompile(`(?i)<\s*\|?\s*(?:system|assistant|developer)\s*\|?\s*>`),
	regexp.MustCompile(`(?i)\[\s*(?:INST|SYSTEM|/SYSTEM)\s*\]`),
}

// scanForInjection scans all of s: text past a cut-off would reach the model
// unscanned. These patterns run at about 5 MB/s, so the body limits above
// bound the cost (about 0.2 s for a full chat body).
func scanForInjection(s string) string {
	for _, p := range injectionPatterns {
		if p.MatchString(s) {
			return p.String()
		}
	}

	return ""
}

// InjectionDefense scans chat messages and uploaded text for known
// prompt-injection phrases. A body it cannot read is rejected, never passed
// on unscanned: otherwise another Content-Type, a malformed form or JSON
// the handler parses differently would skip the scan.
func InjectionDefense(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch mediaType(r) {
		case "application/json":
			inspectJSON(w, r, next)
		case "multipart/form-data":
			inspectMultiPart(w, r, next)
		default:
			http.Error(w, "Content-Type must be application/json or multipart/form-data", http.StatusUnsupportedMediaType)
		}
	})
}

func mediaType(r *http.Request) string {
	mt, _, _ := mime.ParseMediaType(r.Header.Get("Content-Type"))
	return mt
}

// rejectBody answers a body that could not be read or parsed: 413 when it
// hit the size limit, otherwise 400 with msg. The parser's error is only
// logged.
func rejectBody(w http.ResponseWriter, r *http.Request, err error, msg string) {
	if _, ok := errors.AsType[*http.MaxBytesError](err); ok {
		http.Error(w, "request body too large", http.StatusRequestEntityTooLarge)
		return
	}
	log.Printf("[web] %s %s: %s: %v", r.Method, r.URL.Path, msg, err)
	http.Error(w, msg, http.StatusBadRequest)
}

// inspectJSON parses the body exactly as handleChatStream does
// (json.Unmarshal, which rejects trailing data), so both see the same
// messages.
func inspectJSON(w http.ResponseWriter, r *http.Request, next http.Handler) {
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
	// Every turn, not only user turns: the client sends the whole history,
	// so an "assistant" turn may be text the client wrote.
	for _, m := range req.Messages {
		if hit := scanForInjection(m.Content); hit != "" {
			log.Printf("[web-defense] blocked chat request: pattern=%q role=%s route=%s", hit, m.Role, r.URL.Path)
			http.Error(w, "request rejected by injection-defense filter", http.StatusBadRequest)
			return
		}
	}

	r.Body = io.NopCloser(bytes.NewReader(body))
	next.ServeHTTP(w, r)
}

func inspectMultiPart(w http.ResponseWriter, r *http.Request, next http.Handler) {
	r.Body = http.MaxBytesReader(w, r.Body, maxMultipartBytes)
	if err := r.ParseMultipartForm(maxMultipartBytes); err != nil {
		rejectBody(w, r, err, "malformed multipart form")
		return
	}

	for name, vals := range r.MultipartForm.Value {
		for _, v := range vals {
			if hit := scanForInjection(v); hit != "" {
				log.Printf("[web-defense] blocked chat request: pattern=%q field=%q route=%s", hit, name, r.URL.Path)
				http.Error(w, "request rejected by injection-defense filter", http.StatusBadRequest)
				return
			}
		}
	}

	for field, files := range r.MultipartForm.File {
		for _, fh := range files {
			if !ingest.IsSupported(fh.Filename) {
				continue
			}

			hit, err := scanFilePart(fh)
			if err != nil {
				log.Printf("[web-defense] read upload %q: %v", fh.Filename, err)
				http.Error(w, "uploaded document rejected by injection-defense filter", http.StatusBadRequest)
				return
			}
			if hit != "" {
				log.Printf("[web-defense] blocked upload: pattern=%q file=%q field=%q route=%q",
					hit, fh.Filename, field, r.URL.Path)
				http.Error(w, "request rejected by injection-defense filter", http.StatusBadRequest)
				return
			}
		}
	}

	next.ServeHTTP(w, r)
}

func scanFilePart(fh *multipart.FileHeader) (string, error) {
	f, err := fh.Open()
	if err != nil {
		return "", err
	}
	defer f.Close()
	buf, err := io.ReadAll(f) // the form is already capped at maxMultipartBytes
	if err != nil {
		return "", err
	}
	return scanForInjection(string(buf)), nil
}
