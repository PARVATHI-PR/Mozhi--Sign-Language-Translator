# Feature dimension audit

Root implementation declares FEATURES=258 and computes 2×21×3 + 33×4 = 258. The root SentenceGRU LayerNorm and checkpoint metadata use 258; checkpoint records 258 features and 48 frames. The observed audit arrays are 48×258 float32.

The only inspected 276-channel path is kd_mslrt_experiment/prepare_data.py, which explicitly pads 18 all-zero columns after the 258 real channels. The paired CTC model/data interface expects 276. No source for 18 meaningful extra channels was found. Padding is not retained in the Phase 4 audit feature cache. Existing CTC experiment checkpoints are not compatible with 258 inputs without code/model changes; no checkpoint was altered.

Decision: retain 258 for legacy phrase-model compatibility and mark 276 as invalid/experimental until an actual 18-channel specification exists. Do not use the padded CTC result as evidence of a valid feature pipeline.
