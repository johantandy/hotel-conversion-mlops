package main

import (
	"encoding/json"
	"log"
	"os"
	"sync"
)

// logMu serializes appends to the prediction log file so concurrent /predict
// requests can't interleave partial lines.
var logMu sync.Mutex

// PredictionFeatures is the nested `features` object, with keys in the FROZEN §7 order.
// A struct (not a map) guarantees field order — encoding/json emits struct fields in
// declaration order, whereas map keys serialize sorted alphabetically.
type PredictionFeatures struct {
	PriceRatio   float64 `json:"price_ratio"`
	LeadTimeDays float64 `json:"lead_time_days"`
	StarRating   float64 `json:"star_rating"`
	PromoFlag    float64 `json:"promo_flag"`
	DayOfWeek    float64 `json:"day_of_week"`
	Device       string  `json:"device"`
	Market       string  `json:"market"`
}

// PredictionLog is the JSONL record appended per prediction (CONTRACTS.md §7).
// Field order/keys are frozen and match §7 exactly. There is no champion fallback,
// so the served variant/model_version/proba are always internally consistent.
type PredictionLog struct {
	TS           string             `json:"ts"` // RFC3339 UTC
	SearchID     string             `json:"search_id"`
	Variant      string             `json:"variant"` // served variant: champion|challenger
	ModelVersion string             `json:"model_version"`
	Features     PredictionFeatures `json:"features"` // the 7 features, §7 order
	Proba        float64            `json:"proba"`    // P(converted=1)
}

// writePredictionLog appends one JSON line to PREDICTION_LOG_PATH (CONTRACTS.md §7).
// Logging failures are non-fatal: they are logged but do not fail the request.
func (s *server) writePredictionLog(rec PredictionLog) {
	line, err := json.Marshal(rec)
	if err != nil {
		log.Printf("predlog: marshal error: %v", err)
		return
	}
	line = append(line, '\n')

	logMu.Lock()
	defer logMu.Unlock()

	f, err := os.OpenFile(s.cfg.PredictionLogPath, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		log.Printf("predlog: open %s: %v", s.cfg.PredictionLogPath, err)
		return
	}
	defer f.Close()

	if _, err := f.Write(line); err != nil {
		log.Printf("predlog: write %s: %v", s.cfg.PredictionLogPath, err)
	}
}
