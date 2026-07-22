package main

import "hash/fnv"

// assignVariant implements the frozen A/B algorithm (CONTRACTS.md §4.7):
//
//	h = fnv32a(ASSIGN_SALT + ":" + search_id)
//	variant = "challenger" if (h % 100) < challenger_pct else "champion"
//
// Deterministic per (salt, search_id, pct). Uses stdlib hash/fnv.
func (s *server) assignVariant(searchID string) string {
	h := fnv.New32a()
	// Write never returns an error for the in-memory FNV hasher.
	_, _ = h.Write([]byte(s.cfg.AssignSalt + ":" + searchID))

	s.mu.RLock()
	pct := s.challengerPct
	s.mu.RUnlock()

	if int(h.Sum32()%100) < pct {
		return "challenger"
	}
	return "champion"
}

// modelNameForVariant maps variant -> Triton model name (CONTRACTS.md §2.1/§4.7).
func (s *server) modelNameForVariant(variant string) string {
	if variant == "challenger" {
		return s.cfg.ChallengerModel
	}
	return s.cfg.ChampionModel
}
