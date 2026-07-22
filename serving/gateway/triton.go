package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"time"
)

// KServe v2 REST/JSON client for Triton (CONTRACTS.md §5). Stdlib net/http only.

// tritonClient is the shared HTTP client for per-request Triton infer/ready calls. Its
// short timeout keeps a hung upstream from wedging the request path.
var tritonClient = &http.Client{Timeout: 5 * time.Second}

// modelSyncClient is a SEPARATE client for admin delegation to model-sync. promote/
// rollback synchronously download the ONNX artifact + wait on Triton readiness (up to
// ~30s), which far exceeds the 5s infer budget — reusing tritonClient here would make the
// gateway time out and report 502 while model-sync actually succeeds (state ambiguity).
var modelSyncClient = &http.Client{Timeout: 60 * time.Second}

// errModelNotReady signals the routed Triton model reported not-ready (=> HTTP 503).
// Any other infer failure is treated as an upstream error (=> HTTP 502).
var errModelNotReady = errors.New("triton model not ready")

// v2InferInput is one entry of the KServe v2 "inputs" array (CONTRACTS.md §5.1).
type v2InferInput struct {
	Name     string        `json:"name"`
	Shape    []int         `json:"shape"`
	Datatype string        `json:"datatype"` // "FP32" for numerics, "BYTES" for strings
	Data     []interface{} `json:"data"`
}

// v2InferRequest is the POST /v2/models/{name}/infer body (CONTRACTS.md §5.1).
type v2InferRequest struct {
	Inputs  []v2InferInput      `json:"inputs"`
	Outputs []map[string]string `json:"outputs"` // [{"name":"label"},{"name":"probabilities"}]
}

// v2InferOutput is one entry of the KServe v2 "outputs" array (CONTRACTS.md §5.2).
type v2InferOutput struct {
	Name     string        `json:"name"`
	Shape    []int         `json:"shape"`
	Datatype string        `json:"datatype"`
	Data     []interface{} `json:"data"`
}

// v2InferResponse is the infer response body (CONTRACTS.md §5.2).
type v2InferResponse struct {
	ModelName    string          `json:"model_name"`
	ModelVersion string          `json:"model_version"`
	Outputs      []v2InferOutput `json:"outputs"`
}

// buildInferRequest constructs the KServe v2 infer request for a single row: one
// tensor per feature, matching the frozen ONNX signature (CONTRACTS.md §1/§5.1).
// Numerics are FP32; device/market are BYTES. shape [1,1] (batch of 1).
func buildInferRequest(req PredictRequest) v2InferRequest {
	fp32 := func(name string, v float64) v2InferInput {
		return v2InferInput{Name: name, Shape: []int{1, 1}, Datatype: "FP32", Data: []interface{}{v}}
	}
	bytesIn := func(name, v string) v2InferInput {
		return v2InferInput{Name: name, Shape: []int{1, 1}, Datatype: "BYTES", Data: []interface{}{v}}
	}
	return v2InferRequest{
		Inputs: []v2InferInput{
			fp32("price_ratio", *req.PriceRatio),
			fp32("lead_time_days", *req.LeadTimeDays),
			fp32("star_rating", *req.StarRating),
			fp32("promo_flag", *req.PromoFlag),
			fp32("day_of_week", *req.DayOfWeek),
			bytesIn("device", *req.Device),
			bytesIn("market", *req.Market),
		},
		Outputs: []map[string]string{
			{"name": "label"},
			{"name": "probabilities"},
		},
	}
}

// callTritonInfer builds the KServe v2 tensors from req and POSTs to
// {TRITON_URL}/v2/models/{model}/infer, returning proba=probabilities[1] and the
// Triton-reported model_version (CONTRACTS.md §5.1/§5.2).
func (s *server) callTritonInfer(model string, req PredictRequest) (proba float64, modelVersion string, err error) {
	body, err := json.Marshal(buildInferRequest(req))
	if err != nil {
		return 0, "", fmt.Errorf("marshal infer request: %w", err)
	}

	url := s.cfg.TritonURL + "/v2/models/" + model + "/infer"
	httpReq, err := http.NewRequest(http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return 0, "", fmt.Errorf("build infer request: %w", err)
	}
	httpReq.Header.Set("Content-Type", "application/json")

	resp, err := tritonClient.Do(httpReq)
	if err != nil {
		return 0, "", fmt.Errorf("infer POST %s: %w", url, err)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)

	if resp.StatusCode == http.StatusServiceUnavailable {
		return 0, "", errModelNotReady
	}
	if resp.StatusCode != http.StatusOK {
		return 0, "", fmt.Errorf("infer %s: status %d: %s", model, resp.StatusCode, string(raw))
	}

	var out v2InferResponse
	if err := json.Unmarshal(raw, &out); err != nil {
		return 0, "", fmt.Errorf("decode infer response: %w", err)
	}

	for _, o := range out.Outputs {
		if o.Name != "probabilities" {
			continue
		}
		// probabilities is [N,2]; served proba = probabilities[:,1] (CONTRACTS.md §1.3/§5.2).
		if len(o.Data) < 2 {
			return 0, "", fmt.Errorf("probabilities output has %d elements, want >=2", len(o.Data))
		}
		p, ok := o.Data[1].(float64)
		if !ok {
			return 0, "", fmt.Errorf("probabilities[1] is %T, want number", o.Data[1])
		}
		return p, out.ModelVersion, nil
	}
	return 0, "", errors.New("infer response missing 'probabilities' output")
}

// tritonModelReady checks GET /v2/models/{model}/ready (CONTRACTS.md §5.3); used by
// /readyz. Returns true iff Triton responds 200.
func (s *server) tritonModelReady(model string) bool {
	url := s.cfg.TritonURL + "/v2/models/" + model + "/ready"
	resp, err := tritonClient.Get(url)
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, resp.Body)
	return resp.StatusCode == http.StatusOK
}
