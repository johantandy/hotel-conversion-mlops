package main

import (
	"encoding/json"
	"errors"
	"io"
	"log"
	"net/http"
	"time"
)

// PredictRequest is the /predict body: 7 features + search_id (CONTRACTS.md §4.1).
// All fields are required; validation failure => HTTP 400. Numerics are pointers so a
// missing key (nil) is distinguishable from a legitimate 0 value.
type PredictRequest struct {
	SearchID     string   `json:"search_id"`
	PriceRatio   *float64 `json:"price_ratio"`
	LeadTimeDays *float64 `json:"lead_time_days"`
	StarRating   *float64 `json:"star_rating"`
	PromoFlag    *float64 `json:"promo_flag"`
	DayOfWeek    *float64 `json:"day_of_week"`
	Device       *string  `json:"device"`
	Market       *string  `json:"market"`
}

// PredictResponse is the /predict success body (CONTRACTS.md §4.1).
type PredictResponse struct {
	Proba        float64 `json:"proba"`
	ModelVersion string  `json:"model_version"`
	Variant      string  `json:"variant"`
}

// validate enforces that all 7 features + search_id are present and correctly typed
// (CONTRACTS.md §4.1). Type correctness is enforced by the JSON decoder (a string for a
// numeric field, or vice versa, fails decoding); here we enforce presence.
func (req PredictRequest) validate() error {
	if req.SearchID == "" {
		return errors.New("missing or empty search_id")
	}
	if req.PriceRatio == nil {
		return errors.New("missing price_ratio")
	}
	if req.LeadTimeDays == nil {
		return errors.New("missing lead_time_days")
	}
	if req.StarRating == nil {
		return errors.New("missing star_rating")
	}
	if req.PromoFlag == nil {
		return errors.New("missing promo_flag")
	}
	if req.DayOfWeek == nil {
		return errors.New("missing day_of_week")
	}
	if req.Device == nil {
		return errors.New("missing device")
	}
	if req.Market == nil {
		return errors.New("missing market")
	}
	return nil
}

// features returns the 7 features in the frozen §7 order for the prediction log.
func (req PredictRequest) features() PredictionFeatures {
	return PredictionFeatures{
		PriceRatio:   *req.PriceRatio,
		LeadTimeDays: *req.LeadTimeDays,
		StarRating:   *req.StarRating,
		PromoFlag:    *req.PromoFlag,
		DayOfWeek:    *req.DayOfWeek,
		Device:       *req.Device,
		Market:       *req.Market,
	}
}

// handlePredict validates input, assigns variant, calls Triton, logs, and responds
// (CONTRACTS.md §4.1, §4.7, §5, §7). No champion fallback: a challenger error surfaces
// as 503/502 per §4.1, keeping A/B + drift attribution clean.
func (s *server) handlePredict(w http.ResponseWriter, r *http.Request) {
	// 1. Decode + strictly validate. Unknown/extra fields and wrong types => 400.
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20))
	dec.DisallowUnknownFields()

	var req PredictRequest
	if err := dec.Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid request body: "+err.Error())
		return
	}
	// Reject trailing garbage / multiple JSON values.
	if err := dec.Decode(&struct{}{}); err != io.EOF {
		writeError(w, http.StatusBadRequest, "request body must be a single JSON object")
		return
	}
	if err := req.validate(); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}

	// 2. Deterministic A/B assignment (§4.7). This is the served variant, reported to the
	//    client and logged as-is — there is no fallback that could make them disagree.
	variant := s.assignVariant(req.SearchID)
	model := s.modelNameForVariant(variant)

	// 3. Call Triton for the routed model. No fallback: a challenger error is surfaced,
	//    not silently masked by the champion (§4.1). Fault handling is the split
	//    kill-switch (set challenger_pct=0), not per-request rerouting.
	proba, modelVersion, err := s.callTritonInfer(model, req)
	if err != nil {
		if errors.Is(err, errModelNotReady) {
			writeError(w, http.StatusServiceUnavailable, "routed model not ready")
			return
		}
		log.Printf("predict: triton upstream error for search_id=%q: %v", req.SearchID, err)
		writeError(w, http.StatusBadGateway, "triton upstream error")
		return
	}

	// 4. Append the prediction log record (§7). Non-fatal on failure.
	s.writePredictionLog(PredictionLog{
		TS:           time.Now().UTC().Format(time.RFC3339),
		SearchID:     req.SearchID,
		Variant:      variant,
		ModelVersion: modelVersion,
		Features:     req.features(),
		Proba:        proba,
	})

	// 5. Respond 200 (§4.1).
	writeJSON(w, http.StatusOK, PredictResponse{
		Proba:        proba,
		ModelVersion: modelVersion,
		Variant:      variant,
	})
}
