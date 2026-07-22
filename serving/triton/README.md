# serving/triton — Triton model repository

Triton Inference Server serves the two hotel-conversion model roles over KServe v2
REST/JSON on `:8000` (metrics on `:8002`). It is launched with:

```
tritonserver --model-repository=/models --model-control-mode=explicit
```

The host path `serving/triton/model_repository/` is mounted into the container at
`/models` (read-only for Triton; read-write for model-sync). See CONTRACTS.md §2, §8.

## Repository layout

```
serving/triton/model_repository/
  hotel_conversion_champion/      # serves the MLflow Production version
    config.pbtxt                  # committed; frozen by CONTRACTS.md §2.3
    <version>/                    # numbered dir (== MLflow version); NOT committed
      model.onnx                  # projected in by model-sync
  hotel_conversion_challenger/    # serves the @challenger version
    config.pbtxt                  # committed; frozen by CONTRACTS.md §2.3
    <version>/
      model.onnx                  # projected in by model-sync
```

- Only the `config.pbtxt` files (and empty `<version>/.gitkeep` placeholders) live in git.
- Each `<version>` directory name is the **MLflow model-registry version number** for the
  version being served, so Triton's version dir == MLflow version and logs stay
  unambiguous (CONTRACTS.md §2.2).
- The two configs are identical except for `name`.

## config.pbtxt (frozen — must byte-match the ONNX signature)

Both configs declare `platform: "onnxruntime_onnx"` and `max_batch_size: 0`. With batching
disabled, each tensor's `dims` carries the full shape including a leading `-1` dynamic
batch dim, exactly matching the ONNX `initial_types` from CONTRACTS.md §1
(`[None,1]` per feature; `label` `[N]`; `probabilities` `[N,2]`).

- 7 inputs, one per feature: 5 numerics as `TYPE_FP32` `[-1,1]`
  (`price_ratio`, `lead_time_days`, `star_rating`, `promo_flag`, `day_of_week`);
  `device` and `market` as `TYPE_STRING` `[-1,1]` (accepts the KServe v2 `BYTES`
  datatype on the wire, CONTRACTS.md §5).
- 2 outputs: `label` (`TYPE_INT64` `[-1]`), `probabilities` (`TYPE_FP32` `[-1,2]`).
  The gateway serves `proba = probabilities[:,1]`.
- `version_policy: { latest: { num_versions: 1 } }` — serve only the newest projected
  version dir, which under explicit control is whatever model-sync last loaded for the role.

Input/output names, types, and dims are FROZEN by CONTRACTS.md §2.3 and MUST NOT be
edited independently — change CONTRACTS.md first if the interface ever needs to move.

## Models are loaded on demand (explicit control mode)

Triton starts with **no models loaded** (`--model-control-mode=explicit`; no auto-load).
`model-sync` (`serving/model_sync/`, CONTRACTS.md §6) is the ONLY writer of this repository
and the ONLY component that loads/unloads models:

1. Reads the current version for each stage from the MLflow registry (`hotel-conversion`).
2. Downloads that version's `onnx/model.onnx` artifact.
3. Writes it to `MODEL_REPOSITORY_PATH/<model_name>/<version>/model.onnx`.
4. `POST /v2/repository/models/{model_name}/load` to bring it online.
5. Verifies `GET /v2/models/{model_name}/ready` == READY (fail closed on error).
6. `POST /v2/repository/models/{model_name}/unload` for the retired version dir.

Because `model.onnx` files are projected at runtime and never committed, a fresh checkout
contains only the configs — the version dirs fill in once MLflow is seeded and model-sync
reconciles.
