package main

import (
	"log"
	"os"
	"strconv"
)

// Config holds gateway runtime config, sourced from env (CONTRACTS.md §8.3).
type Config struct {
	Port                 string // GATEWAY_PORT (default "8080")
	TritonURL            string // TRITON_URL (e.g. http://triton:8000)
	ModelSyncURL         string // MODEL_SYNC_URL (e.g. http://model-sync:9000)
	ChampionModel        string // CHAMPION_MODEL (hotel_conversion_champion)
	ChallengerModel      string // CHALLENGER_MODEL (hotel_conversion_challenger)
	AssignSalt           string // ASSIGN_SALT
	DefaultChallengerPct int    // DEFAULT_CHALLENGER_PCT (0..100)
	PredictionLogPath    string // PREDICTION_LOG_PATH
	AdminToken           string // ADMIN_TOKEN — bearer token gating /admin/*; empty => admin disabled
}

// getenv returns the env value for key, or def if unset/empty.
func getenv(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return def
}

// loadConfig reads Config from the environment (CONTRACTS.md §8.3), applying the
// frozen defaults and clamping the initial split to 0..100.
func loadConfig() Config {
	cfg := Config{
		Port:              getenv("GATEWAY_PORT", "8080"),
		TritonURL:         getenv("TRITON_URL", "http://triton:8000"),
		ModelSyncURL:      getenv("MODEL_SYNC_URL", "http://model-sync:9000"),
		ChampionModel:     getenv("CHAMPION_MODEL", "hotel_conversion_champion"),
		ChallengerModel:   getenv("CHALLENGER_MODEL", "hotel_conversion_challenger"),
		AssignSalt:        getenv("ASSIGN_SALT", "hotel-conversion-v1"),
		PredictionLogPath: getenv("PREDICTION_LOG_PATH", "/var/log/predictions/predictions.jsonl"),
		AdminToken:        getenv("ADMIN_TOKEN", ""),
	}

	pctStr := getenv("DEFAULT_CHALLENGER_PCT", "0")
	pct, err := strconv.Atoi(pctStr)
	if err != nil {
		log.Printf("config: DEFAULT_CHALLENGER_PCT=%q invalid (%v); defaulting to 0", pctStr, err)
		pct = 0
	}
	if pct < 0 {
		pct = 0
	}
	if pct > 100 {
		pct = 100
	}
	cfg.DefaultChallengerPct = pct

	return cfg
}
