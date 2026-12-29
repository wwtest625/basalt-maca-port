# Muse Glimmer 1.5 30B

Experimental text backend, one session on one GPU. Build with `-DBASALT_MODELS=muse_glimmer`.
Use the [official GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF), not the assistant or projector:

```sh
python3 tools/convert/convert.py --gguf Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --no-vision --out Muse.basalt
```

The converter copies Q4_K blocks and F32 tensors unchanged. The release already folds centered RMSNorm offsets
and the query multiplier into norm tensors. Projections quantize activations to Q8_1 at inference; unchanged weights
do not imply identical logits to a different runtime.

On MACA, the loader repacks large projections in device memory without changing the model file.
The four-bit codes and scale/min pairs are interleaved across 16 output channels.
Each 256-weight block uses a separate 32-byte scale/min table entry
(about 3139 MiB extra across the model). Loading also needs one temporary matrix, at most 722 MiB,
released before allocating KV. Embeddings and the narrow K/V projections keep their GGUF layout.
The parity test includes input packing in its timings and reports bandwidth using the original
144-byte blocks counted once per projection, not measured HBM traffic.

Packed projections use INT8 matrix instructions for 16 prompt rows at a time and 4, 2 or 1 rows
for the tail and decode. The kernel masks the K dimension into eight-byte dots before scaling,
rounds the min product before subtraction and sums in the single-row reference order. Combining
all 32 products before scaling would change the inputs of later quantizers.

Prefill runs up to 64 rows at a time. FP16 KV is allocated up front: 39 rings of 2111 cells (2048 visible,
63 to keep a batch's last write from evicting a key its first query needs) and 13 full caches
of `--max-context` cells, 1024 bytes per cell. The 1,048,576 limit is architectural, not a tested context length.
Start with a short context. Vision, tools, speculative decoding and persisted KV are not supported yet.

`--diag-serial-prompt --diag-logits FILE` records the single-row reference. The isolated lab harness
`tools/muse_glimmer_accept.py` expects the saved P2.2 binary and token fixtures, the single-model build with
`BUILD_TESTING=ON`, and the separate Q4 parity target. Without `--run` it checks fixture hashes only.
The live suite compares all serial logits (including the second softmax tile at position 128) and the
generated rows after batched prefill against P2.2. It checks prefixes ending at positions 2047, 2048
and 2049 for the logical window and 2111, 2112 and 2176 for the physical ring wrap. Timing runs omit
logit dumps. The suite retains logs and raw logits under the run directory.

## Assistant integration notes

The official Q4_K assistant is a separate `dflash` GGUF (81 tensors: 36 Q4_K, 32 F32, 13 BF16). Its five
layers use noncausal 16-token blocks, 2048 sliding attention, 32 query and **8** KV heads of width 128.
It has no standalone embedding or language head. Its mask ID is 201818. Vocabulary, token types and merges
match the target, but `pre` says `llama4` rather than `inkling2`; tokenize with the target only.
The five residual taps feed `fc.weight` [33280,6656] in GGUF order. Resolve the `target_layers` numbering
`[2,14,26,38,50]` against reference activations before wiring the existing feature buffers. Each layer needs
both attention and FFN convolutions (kernel 2, group 16). The rank-256 predecessor/successor selector takes
top 16; its two BF16 vocabulary tables are not ordinary Q4_K projections. Draft KV and rejected target rows
must not advance the committed window.
