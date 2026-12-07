## Qwen4 lexical lookup on CV84X6

Use an empty output directory and the pinned Qwen4 offline reference volume. The exporter reads the three hash multipliers, the 16 head widths and 1,024 official BF16 rows spanning the requested physical table boundary. The source revision used for validation was `849378c8db0d4537b7c6731738147378729d8920`.

```sh
python "$compiler/python/test/qwen4_ple_probe/build.py" "$volume" --boundary 1
model_tool --info ple_probe.bmodel
```

The compile environment needs the repository's Python modules and TPU-MLIR tools on its paths. The native A16Gather compiler needs a writable PPL cache.

| Network | Input | Output |
| --- | --- | --- |
| `ple_hash` | Eight raw token windows, INT32, ordered current, previous, older. Use EOS for missing history. | Head-local row numbers, shape [8, 16]. Every supported head width is below the exact integer limit of FP32. |
| `ple_portable` | Eight INT32 indices into the 1,024-row fixture. Row 512 is the first row of the next physical table. | Shape [8, 128], FP32. The TPU reads packed bytes and scales, expands each byte into two signed nibbles, then multiplies by the row scale. |

The `ple_three` network accepts the same lookup indices and packs eight signed 3-bit channels into three bytes. The combined probe exposes all three networks independently. Deploying the whole model requires mapping head-local indices to the full tables and wiring the resulting embeddings into the decoder. `ple_gather.bmodel` is a separate native A16Gather comparison that rounds its output to FP16.

## Complete lexical tables and QSA

```sh
python "$compiler/python/test/qwen4_ple_probe/full.py" "$volume" "$output/lexical.bmodel"
python "$compiler/python/test/qwen4_ple_probe/embedding.py" "$volume"
python "$compiler/python/test/qwen4_ple_probe/qsa.py" "$checkpoint" --layer 3 --capacity 2304
```

The full lexical exporter packs all 160,003,584 physical rows, including 498 trailing rows outside the hash vocabulary. It builds one network per head. `ple_ids` returns 16 contiguous INT32 vectors. Dispatch each vector to the corresponding `ple_head_XX`. Bind the first 15 head outputs to the matching input ports on the last head, which assembles the complete embedding on the TPU. The resulting BModel contains its own scales and coefficients.

The QSA probe accepts a checkpoint directory with the official configuration and indexer weights. `qsa_group` projects four hidden states, applies normalization and RoPE, and returns four queries and one compressed key. Submit a key to the cache once its group is complete. `qsa_select` takes one projected query, the key cache and the current valid-token count. It computes scores in FP32, applies the causal mask and returns physical positions in score order plus the incomplete tail. These subnets use multiply and reduction operations for FP32 projections and scores.

The CV84X6 exporters compile `ple_ids`, `qsa_group`, and `qsa_select` for one TPU core. On the board, four-core `ple_ids` and `qsa_group` each timed out on their first dispatch. The single-core builds completed the full lexical lookup and both 2,077- and 2,304-token QSA cases on the same inputs. All selected sets matched the stable FP32 reference. For nonzero inputs, full ordering matched 28 of 29 and 247 of 256 over-budget rows respectively.

## Decoder routing and sparse attention gate

Run each exporter in a writable output directory with the same compiler environment.

```sh
python "$compiler/python/test/qwen4_ple_probe/routing.py" "$volume/config/config.json"
python "$compiler/python/test/qwen4_ple_probe/sparse_gate.py" "$checkpoint" --layer 3
```

For a single decoder row, feed the dense network's logits to `qwen4_route`. It returns eight expert IDs in ascending accumulation order and their normalized FP32 weights. Dispatch the expert bank in that order. Feed the eight outputs, the weights, and the dense network's shared output, injection and skip tensors to `qwen4_merge`. The merge graph uses BF16 multiplication and BF16 rounding after each addition. Compiling this graph in F32 changes the residual.

`qwen4_sparse_gate_3` takes four rows of the four-stream residual and returns the mixed hidden states and injection weights. The exporter reads the four gate weights for the selected sparse layer from the official checkpoint. The single-core graph implements the FP32 projections with elementwise multiplication and reduction.

## Single-file decoder and vision export

Use the official checkpoint and the verified reference volume. The output directory must be new. The converter builds all 40 decoder layers, each sparse projection and attention stage, the vision stem and 27 blocks, the merger, vocabulary projection and greedy selection. Each component targets one CV84X6 core. The decoder uses one row per routed expert bank. On CV84X6 the eight-row MLP can return incorrect values with the mailbox reporting success. Replaying the same real hidden state and expert IDs on the single-row bank isolates that error. The BF16 embedding uses the original table directly. Pass `--embedding w4` for the smaller grouped W4 table.

```sh
python "$compiler/python/test/qwen4_ple_probe/single.py" \
  "$checkpoint" "$volume" "$output" --jobs 4 --lexical "$validated_lexical"
```

The optional lexical file is the complete 17-network output of `full.py`. Omitting it rebuilds all heads. The output contains one BModel, its manifest and the five non-weight configuration and tokenizer files. The converter reads the final FlatBuffer and checks each executable subnet, core count and network name before publishing the directory.

When building the lexical table from the checkpoint, `--fit-ple-scale` fits one signed FP16 scale per row by alternating code assignment and least-squares scale estimation. This retains the same physical size. Keep the default for replaying the original max-absolute 3-bit export.

For a four-bit lexical table, build with `--ple-bits 4 --fit-ple-scale`. The CV84X6 capacity profile pairs this with `--embedding w8 --compact-text`. This uses grouped W8 for the token embedding, vocabulary projection and supported dense decoder matrices. Hyperconnection gates and router precision follow the existing selective decoder policy. Routed experts retain their grouped W4 weights. The same service runtime can load either layout.

The device M-RoPE step in `text_positions` accepts the current cursor and one feature ordinal. Text uses -1. For the compiled 16×16 patch grid, the 64 merged image features use ordinals 0 through 63 in raster order. The graph produces the three absolute position IDs, the corresponding rotary tensors and the next cursor. Each text token advances by one and the last image feature advances by eight. Use the paired ARM64 service release for this network interface.

For the 35B-A3B compact profile, add `--fuse-decode` to the single-BModel build. Layers 1–39 each contain the scalar trunk, router, indexed W4 expert bank and BF16 residual merge. Layer 0 retains its eight-row prefill and original expert graph. The deployment manifest lists the fused layers. Use a service build that recognizes this field. The merged function preserves the original convolution, recurrent and lexical history outputs.

## Block-parallel short-prompt prefill

Add `--prefill-rows N` with `--compact-text` to export a joined
`qwen4_prefill_layer_{layer}_{N}` for each decoder layer. Add
`--prefill-linear-prefix` for the lower-dispatch profile, which enables blocks
in layers 0–2 for this checkpoint. Choose 2, 4, or 8 rows to
fit the fixed eight-row embedding and PLE tile. A complete block uses the joined
trunk and router, calls the single-row expert bank for each valid token, then
uses `qwen4_merge_{N}`. The final partial block goes through the single-row
tail path. The output head receives only the last valid residual row.

With `--fuse-decode`, the same BModel contains the fused scalar layers for the
tail and for layers outside the selected set. Each block-enabled layer also has
its own single-row experts. The final inventory
check validates both paths against the actual BModel graph names. The manifest
lists `prefill_rows` and `prefill_layers`. See [the prefill interface and replay
commands](prefill.md) for state layout, measurements, and the 37-token comparison.
