package main

import "net/http"

// handleHealthz is liveness: 200 as long as the process is up (CONTRACTS.md §4.2).
// No dependency checks.
func (s *server) handleHealthz(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

// handleReadyz is readiness: 200 only when the champion Triton model is READY (§4.3).
func (s *server) handleReadyz(w http.ResponseWriter, r *http.Request) {
	if s.tritonModelReady(s.cfg.ChampionModel) {
		writeJSON(w, http.StatusOK, map[string]string{"status": "ready"})
		return
	}
	writeJSON(w, http.StatusServiceUnavailable, map[string]string{"status": "not_ready"})
}
