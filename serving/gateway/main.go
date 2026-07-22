// Command api-gateway is the production front door for hotel-conversion predictions.
// It validates input, does deterministic A/B split, calls Triton over KServe v2 REST,
// logs predictions, and exposes ops/admin endpoints. See CONTRACTS.md §4-§8.
//
// STDLIB ONLY — do not add external dependencies.
package main

import (
	"crypto/subtle"
	"log"
	"net/http"
	"strings"
	"sync"
	"time"
)

// server holds shared runtime state.
type server struct {
	cfg Config

	mu            sync.RWMutex // guards challengerPct
	challengerPct int          // current A/B split, 0..100 (CONTRACTS.md §4.6)
}

func main() {
	cfg := loadConfig()
	s := &server{cfg: cfg, challengerPct: cfg.DefaultChallengerPct}

	mux := http.NewServeMux()
	mux.HandleFunc("POST /predict", s.handlePredict) // CONTRACTS.md §4.1
	mux.HandleFunc("GET /healthz", s.handleHealthz)  // §4.2
	mux.HandleFunc("GET /readyz", s.handleReadyz)    // §4.3
	// Admin routes mutate the serving state (model version / traffic split), so they are
	// gated by a bearer token (ADMIN_TOKEN). See requireAdmin.
	mux.HandleFunc("POST /admin/promote", s.requireAdmin(s.handlePromote))   // §4.4
	mux.HandleFunc("POST /admin/rollback", s.requireAdmin(s.handleRollback)) // §4.5
	mux.HandleFunc("POST /admin/split", s.requireAdmin(s.handleSplit))       // §4.6

	addr := ":" + cfg.Port
	srv := &http.Server{
		Addr:              addr,
		Handler:           mux,
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       10 * time.Second,
		WriteTimeout:      15 * time.Second,
		IdleTimeout:       60 * time.Second,
	}
	log.Printf("api-gateway listening on %s", addr)
	log.Fatal(srv.ListenAndServe())
}

// requireAdmin wraps an admin handler with bearer-token auth. Requests must carry
// `Authorization: Bearer <ADMIN_TOKEN>`; the compare is constant-time. If ADMIN_TOKEN
// is unset the admin surface is disabled entirely (503), so the mutating endpoints are
// never reachable unauthenticated (CONTRACTS.md §4.4-§4.6).
func (s *server) requireAdmin(h http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if s.cfg.AdminToken == "" {
			writeError(w, http.StatusServiceUnavailable, "admin disabled: ADMIN_TOKEN not set")
			return
		}
		const prefix = "Bearer "
		auth := r.Header.Get("Authorization")
		if !strings.HasPrefix(auth, prefix) ||
			subtle.ConstantTimeCompare([]byte(auth[len(prefix):]), []byte(s.cfg.AdminToken)) != 1 {
			writeError(w, http.StatusUnauthorized, "unauthorized")
			return
		}
		h(w, r)
	}
}
