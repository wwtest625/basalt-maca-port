# Muse Glimmer 1.5 30B

Experimental text backend, one session on one GPU. Build with `-DBASALT_MODELS=muse_glimmer`.
Use the [official GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF), not the assistant or projector:

```sh
python3 tools/convert/convert.py --gguf Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --no-vision --out Muse.basalt
```

The converter copies Q4_K blocks and F32 tensors unchanged. The release already folds centered RMSNorm offsets
and the query multiplier into norm tensors. Projections quantize activations to Q8_1 at inference; unchanged weights
do not imply identical logits to a different runtime.

Prefill currently runs one row at a time. FP16 KV is allocated up front: 39 rings of 2048 cells and 13 full caches
of `--max-context` cells, 1024 bytes per cell. The 1,048,576 limit is architectural, not a tested context length.
Start with a short context. Vision, tools, speculative decoding and persisted KV are not supported yet.
