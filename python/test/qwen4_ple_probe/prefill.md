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
| `dense_skip` | `N×8192` | residual before the MoE update |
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
`qwen4_merge_{N}`:

```
for layer:
    block = run(qwen4_prefill_layer_{layer}_{N}, residual, states...)
    banks = [run(qwen4_experts_{layer}_1, block.hidden[r], block.ids[r]) for r in range(N)]
    residual = run(qwen4_merge_{N}, banks, block.weights, block.shared,
                   block.injection, block.skip)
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

The same check with the same packed weights (`weights.npz` hashes equal) shows the
kernel, not the export, is the source. It is therefore kept out of the block
graph and the row-wise bank remains the correctness path.

### Dispatch counts

Counts and bytes are measured with `prefill_sim.py`: every dispatched network is
counted once, and its declared input plus output port bytes are added, matching
the static port accounting used for the decode profiles. The simulator entry
supports `--dry-run`, which walks the identical plan and inventory without
forwarding, so a 37-token plan can be counted exactly. The block total is derived
from that same inventory plus the measured `qwen4_prefill_layer_*` ports, because
loading the 31.8 GB reference BModel and the 18 GB block BModel in one CModel
process exceeds the host memory budget.

Official `text2` prompt, 37 tokens, width 8, four full blocks and a five-row tail:

| Path | Dispatches | Declared port bytes |
| --- | ---: | ---: |
| Row-wise fused candidate | 3928 | 8,580,379,092 |
| Block prefill (experts row-wise) | 4180 | 5,284,838,868 |

The block path moves 38.4% fewer bytes: the recurrent state (2,097,152 B per
row) and the convolution and lexical tails are moved once per block instead of
once per row. Dispatch count rises 6.4% because the fused single-row layer packs
the expert bank into its one dispatch while the block must keep the bank
row-wise; the win there is wall time, not call count.

CModel timings for layer 17, eight rows:

| Step | Block | Row-wise | Ratio |
| --- | ---: | ---: | ---: |
| Trunk + router | 14.92 s | 51.35 s | 3.44x |
| Residual merge | 0.20 s | 1.60 s | 8.00x |
| Expert bank | 31.85 s | 32.34 s | 1.02x |
| Layer total | 46.97 s | 85.29 s | 1.82x |

If the multi-row expert bank is accepted later, the block graph can fold it back
in and a full block would reach every layer in one dispatch, which is the design
this profile is shaped for. Until then the row-wise bank is the correctness path.

### Reproduce

```sh
# Export one block layer and its controls (real weights, official checkpoint).
python3 export_dense_rows.py --checkpoint "$checkpoint" --layer 17 --rows 8 --out dense17r8
python3 export_routing_rows.py --config "$checkpoint/config.json" --rows 8 --out routing8
python3 join_block.py --layer 17 --rows 8 --dense dense17r8/qwen4_dense_17_8 \
  --route routing8 --out block17r8
```

`compare_block.py` and `compare_experts.py` replay the same fixtures through the
block and row-wise branches and print one JSON record per comparison.
