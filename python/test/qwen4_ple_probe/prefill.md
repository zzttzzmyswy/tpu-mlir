## Block-parallel Qwen4 prefill

The decode path submits one query row per decoder layer. A short prompt therefore
pays one complete layer chain per token before the first generated token, which
dominates cold time-to-first-token. This profile adds fixed-row *block* graphs so
a block of up to `width` prompt rows traverses the trunk, router and residual
merge in one dispatch, while the model stays a single BModel and all model
computation stays on the TPU.

### Block and tail convention

`prefill.blocks(length, width)` groups prompt rows in token order:

| Prompt | Blocks | Tail |
| --- | --- | --- |
| 37, width 8 | `(0,8) (8,8) (16,8) (24,8)` | 5 rows |
| 8, width 8 | `(0,8)` | none |
| 9, width 8 | `(0,8)` | 1 row |

Only full blocks use the block graphs. The `length % width` remainder always runs
the existing single-row path. Padding a short block with repeated tokens is not
allowed: it would advance the recurrent state, the QSA cache and the consumed
token history past the prompt. A tail that runs row-wise keeps every block
independent of how the prompt was split.

### Subgraph interface

`--prefill-rows N` exports, for every decoder layer, one joined function
`qwen4_prefill_layer_{layer}_{N}` built from the same lowered parts as the decode
fused layer:

| Port | Shape | Meaning |
| --- | --- | --- |
| `dense_residual` | `N×8192` | four hyper-connection streams of the block |
| `dense_conv_history` | `8192×3` | GDN convolution tail before the block |
| `dense_recurrent_state` | `32×128×128` | GDN state before the block |
| `dense_ngram_rows` | `N×2048` | lexical rows (layers with PLE only) |
| `dense_ple_history` | `8192×9` | PLE convolution tail (layers with PLE only) |

Outputs, in order:

| Port | Shape | Meaning |
| --- | --- | --- |
| `dense_expert_input` | `N×2048` | hidden state for expert dispatch |
| `dense_skip` | `N×8192` | residual before the MoE update (linear layers only) |
| `dense_injection` | `N×4` | hyper-connection injection gate |
| `dense_shared` | `N×2048` | shared-expert output |
| `route_expert_ids` | `N×8` int32 | selected experts per row, accumulation order |
| `route_weights` | `N×8` | normalized gate weights |
| `dense_conv_out` | `8192×3` | GDN convolution tail after the block |
| `dense_state_out` | `32×128×128` | GDN state after the block |
| `dense_ple_out` | `8192×9` | PLE convolution tail after the block |

Rows inside the block are processed in ascending token order by the exported
graph, so `conv_out`, `state_out` and `ple_out` are the state after the last row
of the block and can be stored as the next block's input.

The caller keeps the expert bank row-wise and finishes the block with
`qwen4_merge_{N}`. A sparse layer uses the exact residual it received after
QSA as the merge skip. The exported sparse graph omits the aliased
`dense_residual` output.

```
for layer:
    block = run(qwen4_prefill_layer_{layer}_{N}, residual, states...)
    banks = [run(qwen4_experts_{layer}_1, block.hidden[r], block.ids[r]) for r in range(N)]
    skip = residual if sparse else block.skip
  residual = run(qwen4_merge_{N}, banks, block.weights, block.shared,
                   block.injection, skip)
```

Routed experts stay row-wise because the multi-row Mlp kernel is not
bit-identical to the row-wise bank on the CV84X6 simulator (see below). The
router itself runs in the block graph, so the selection is computed once per
block instead of once per row.

### Numerics

Official checkpoint (`849378c8`), real token embeddings, CV84X6 host simulator,
`tpu-mlir:1.30.2-38`.

Layer 17 (linear attention), eight rows, block graph versus the same weights run
one row at a time:

| Output | Elements | Bit-exact |
| --- | ---: | ---: |
| hidden | 16384 | 16384 |
| skip | 65536 | 65536 |
| injection | 32 | 32 |
| shared | 16384 | 16384 |
| expert ids | 64 | 64 |
| weights | 64 | 64 |
| conv state | 24576 | 24576 |
| recurrent state | 524288 | 524288 |
| merge residual | 65536 | 65536 |

The eight-row expert bank is the one subgraph that does not match:

| Subgraph | Elements | Bit-exact | Largest difference |
| --- | ---: | ---: | ---: |
| `qwen4_experts_17_8` vs 8 × `qwen4_experts_17_1` | 131072 | 81959 | 1/512 |

The packed weights have equal SHA-256 digests. The block path uses the single-row
bank for all expert evaluations.

### Full-model experiment

The fixed `text2` request contains 37 tokens. An eight-row width produces four
full blocks and a five-row scalar tail. The replay counts one submission per
network invocation and sums its declared input and output port bytes.

| Path | Dispatches | Declared port bytes |
| --- | ---: | ---: |
| Fused scalar baseline | 3,928 | 8,580,379,092 |
| Block prefill in layers 0–2 with single-row experts | 3,884 | 8,332,597,716 |
| Corrected all-layer block prefill with single-row experts | 4,180 | 5,274,353,108 |
| Initial all-layer experiment with an aliased sparse skip | 4,180 | 5,284,838,868 |

The 234-network experiment failed the real request comparison. The scalar and
block paths returned token IDs 248046 and 3709. The comparison found 367 of
248,320 vocabulary scores exactly equal and a maximum absolute difference of
15.78125. The lexical results and all measured state and residual entries from
layers 0–2 matched. Layer 3 matched all QSA indices and cache state, then
diverged at the MoE residual for each complete block. Later layer inputs already
included that difference. With the same eight real post-QSA input rows, the
legacy sparse block returned an aliased residual port with 0 of 65,536 elements
matching the input. Hidden states, injections, shared expert output, expert
IDs, and gate weights all matched the scalar reference. The revised sparse
interface keeps the residual in the caller for the merge. Replaying the
corrected graph on the saved post-QSA input matched all 65,536 residual
elements. The full scalar and block layer paths took 47.28 s and 34.51 s in
this host CModel run, with loading excluded.

The corrected 234-network single file ran the same 37 tokens and returned
token 248046. All 248,320 FP32 logits and 1,180 state and residual digests
matched the scalar reference. The measured CModel computation times were
20,013.82 s for the scalar reference and 11,783.93 s for the corrected
all-layer block path. Both timings cover prompt input through greedy
selection and exclude model loading and trace hashing. The runs took place
at different times on a shared host.

Use `--prefill-linear-prefix` to enable blocks only before the first QSA layer.
The 160-network file enables layers 0–2 and uses the scalar graphs for layers
3–39 and all partial tails. The manifest lists the selected layers.
The same real request returned token 248046, with all 248,320 logits and
1,180 state and residual digests matching the scalar path. Its CModel time
was 17,630.85 s under the same timing scope.

For the 37-token prompt, the linear-prefix profile reduces submissions by
44 and declared port bytes by 247,781,376. The all-layer profile reduces
declared port bytes by 3,306,025,984. Port bytes describe the static tensor
interfaces.

### Layer 17 CModel timing

A single run used the same eight rows derived from real token embeddings and
zero convolution and recurrent state on both paths. Every graph came from the
234-network combined BModel. The timer covers the full layer, from input
submission to returned residual and state, including scalar expert execution.
BModel extraction and loading were outside the timed regions.

| Path | Wall time | Dispatches | Declared port bytes |
| --- | ---: | ---: | ---: |
| Fused scalar layer, eight calls | 134.42 s | 8 | 35,651,584 |
| Block trunk, eight scalar experts, block merge | 73.13 s | 10 | 6,751,488 |

All 65,536 residual, 24,576 convolution history, and 524,288 recurrent state
elements matched bit for bit. The Multica MYS-3294 evidence includes the
timing JSON, the input fixture and the layer timing script. These measurements
cover one layer on the host CModel.

### Reproduce

Use the pinned CV84X6 compiler and CModel environment and the official Qwen4
weights at revision `849378c8db0d4537b7c6731738147378729d8920`. Set
`probe` to the directory containing this page and `lexical` to the validated
17-network lexical BModel used for the scalar baseline.

```sh
python "$probe/single.py" "$checkpoint" "$volume" "$baseline" \
  --capacity 2304 --embedding w8 --compact-text --fuse-decode --lexical "$lexical"
python "$probe/single.py" "$checkpoint" "$volume" "$candidate" \
  --capacity 2304 --embedding w8 --compact-text --fuse-decode --lexical "$lexical" \
  --prefill-rows 8
# Append --prefill-linear-prefix on the candidate build for the 160-network profile.
python "$probe/replay_prefill.py" \
  --baseline "$baseline" --candidate "$candidate" \
  --config "$checkpoint/config.json" --out "$evidence"
```

Use the verified PR #3 scalar BModel as the baseline when available. The replay
checks the actual graph names, exercises both schedulers with real port shapes
for 8, 9, and 37 tokens, then runs the fixed 37-token prompt in separate
processes. `--dry-run` stops after metadata checks without loading weights.
`--layerwise --scratch "$scratch"` extracts the validated input BModels and
loads one complete execution stage at a time. Each layer receives the preceding
layer's computed activations and preserves causal state through the whole
prompt. The extraction tool needs a writable BModel file and scratch space for
the extracted networks. Use an isolated writable copy when the source is
read-only.

Each run writes the complete logits array and a JSON report with raw dispatch
counts, per-network port sizes, and state digests at 8, 16, 24, 32, and 37
tokens. The trace includes each QSA selection, K/V, compressed keys, partial
groups, GDN recurrence, and PLE history. The comparison checks the generated
token, all vocabulary scores and every required trace entry. It exits with
failure if any bits differ.

Monolithic timings cover prompt submission through greedy selection and exclude
model loading and digest hashing. Layerwise timings sum the same computation
between those endpoints, with individual stages timed after loading. They also
exclude extraction and stage loading. Use the same replay mode on both paths
for a timing comparison.
