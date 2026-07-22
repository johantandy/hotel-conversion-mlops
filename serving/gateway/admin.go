package main

import (
	"bytes"
	"encoding/json"
	"io"
	"log"
	"net/http"
)

// SplitRequest is the /admin/split body (CONTRACTS.md §4.6).
type SplitRequest struct {
	ChallengerPct *int `json:"challenger_pct"`
}

// syncResponse is the (subset of the) model-sync /promote|/rollback response we read.
// model-sync is the ONLY component that talks to the MLflow registry and drives the
// Triton model-control load/unload API (CONTRACTS.md §6). The gateway never shells out
// or calls Triton model-control directly; it delegates over HTTP. This is the documented
// seam: swapping model-sync's implementation (or pointing MODEL_SYNC_URL elsewhere)
// needs no gateway change.
type syncResponse struct {
	ChampionVersion string `json:"champion_version"`
}

// callModelSync POSTs an empty JSON body to {MODEL_SYNC_URL}{path} and returns the
// reported champion_version (CONTRACTS.md §6.1). It returns ok=false on any failure.
func (s *server) callModelSync(path string) (championVersion string, ok bool) {
	url := s.cfg.ModelSyncURL + path
	req, err := http.NewRequest(http.MethodPost, url, bytes.NewReader([]byte("{}")))
	if err != nil {
		log.Printf("admin: build model-sync request %s: %v", url, err)
		return "", false
	}
	req.Header.Set("Content-Type", "application/json")

	// Use the long-timeout model-sync client, NOT the 5s infer client: promote/rollback
	// wait on Triton readiness (~30s) and would otherwise spuriously time out.
	resp, err := modelSyncClient.Do(req)
	if err != nil {
		log.Printf("admin: model-sync %s: %v", url, err)
		return "", false
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)

	if resp.StatusCode != http.StatusOK {
		log.Printf("admin: model-sync %s: status %d: %s", url, resp.StatusCode, string(raw))
		return "", false
	}

	var sr syncResponse
	if err := json.Unmarshal(raw, &sr); err != nil {
		log.Printf("admin: decode model-sync %s response: %v", url, err)
		return "", false
	}
	return sr.ChampionVersion, true
}

// handlePromote delegates to model-sync POST /promote (CONTRACTS.md §4.4/§6.1).
func (s *server) handlePromote(w http.ResponseWriter, r *http.Request) {
	ver, ok := s.callModelSync("/promote")
	if !ok {
		writeError(w, http.StatusBadGateway, "model-sync promote failed")
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{
		"status":           "promoted",
		"champion_version": ver,
	})
}

// handleRollback delegates to model-sync POST /rollback (CONTRACTS.md §4.5/§6.1).
func (s *server) handleRollback(w http.ResponseWriter, r *http.Request) {
	ver, ok := s.callModelSync("/rollback")
	if !ok {
		writeError(w, http.StatusBadGateway, "model-sync rollback failed")
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{
		"status":           "rolled_back",
		"champion_version": ver,
	})
}

// handleSplit sets the gateway-local A/B split (CONTRACTS.md §4.6). Gateway-only state;
// no registry/Triton call. Out-of-range => 400.
func (s *server) handleSplit(w http.ResponseWriter, r *http.Request) {
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<16))
	dec.DisallowUnknownFields()

	var req SplitRequest
	if err := dec.Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid request body: "+err.Error())
		return
	}
	if req.ChallengerPct == nil {
		writeError(w, http.StatusBadRequest, "missing challenger_pct")
		return
	}
	pct := *req.ChallengerPct
	if pct < 0 || pct > 100 {
		writeError(w, http.StatusBadRequest, "challenger_pct must be in 0..100")
		return
	}

	s.mu.Lock()
	s.challengerPct = pct
	s.mu.Unlock()

	writeJSON(w, http.StatusOK, map[string]int{"challenger_pct": pct})
}
