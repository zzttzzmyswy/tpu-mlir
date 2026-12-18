# CV84X6 全系静态编译与升级清单

下表对应实际运行的四核命令。**网络数**按 BModel 中的 Net 计，**档位数**为所有 Net 的 Parameter 数之和。PP-OCR 一行汇总四个文件。两个 Qwen4 旧基卷各保留 29 个单核视觉档位。

| 序号 | 模型 | 网络 | 档位 | 参数要点 |
| ---: | --- | ---: | ---: | --- |
| 1 | Qwen3.5-4B | 190 | 915 | W4BF16，BF16 LM，6 档 ViT |
| 2 | Qwen3.5-9B | 190 | 915 | W4BF16，BF16 LM，6 档 ViT |
| 3 | Qwen3.6-35B-A3B | 540 | 1,543 | AutoRound INT4，BF16 LM，分段解码 |
| 4 | Huihui Qwen3.6-35B-A3B R10 | 540 | 1,543 | 配套 W4 权重，BF16 LM，分段解码 |
| 5 | Qwen3.8-27B | 292 | 1,493 | RedHatAI INT4，MTP-1，BF16 LM |
| 6 | MiniCPM-V 4.7-35B-A3B | 334 | 1,312 | AWQ，BF16 LM，SigLIP 16×/4× |
| 7 | Qwen4-35B-A3B | 257 | 1,246 | W4BF16，BF16 LM，QSA，CPU W4 PLE |
| 8 | Huihui Qwen4-35B-A3B | 257 | 1,246 | W4BF16，BF16 LM，QSA，CPU W4 PLE |
| 9 | Qwen3-Embedding-0.6B | 13 | 53 | BF16 |
| 10 | Qwen3-Reranker-0.6B | 12 | 48 | BF16 |
| 11 | WeMM-Embedding-Omni-0.9B | 7 | 41 | F16 |
| 12 | WeMM-Embedding-Omni-3B | 7 | 41 | BF16 |
| 13 | Valen-Decision-1.5-0.8B | 8 | 42 | BF16 |
| 14 | Qwen3-ASR-0.6B | 24 | 88 | 编码、解码均为 BF16，group size 128 |
| 15 | Qwen3-ASR-1.7B | 24 | 88 | 编码、解码均为 BF16，group size 128 |
| 16 | FireRedASR2-AED | 4 | 16 | 编码、交叉 KV、解码均为 BF16 |
| 17 | PP-OCRv6 Medium + PP-DocLayoutV4 | 4 | 15 | 检测与识别 F16，布局 BF16，4 个 BModel |
| 18 | PaddleOCR-VL-1.8 | 21 | 105 | 预填充、解码与视觉均为 BF16 |
| 19 | SigLIP2-Base-Patch16-224 | 2 | 6 | 视觉/文本均原生 BF16（视觉 LN F32），外置 EMBF v1，`b=1/4/8` |
| 20 | SigLIP2-SO400M-Patch14-384 | 2 | 6 | 视觉/文本均原生 BF16（视觉 LN F32），外置 EMBF v1，`b=1/4/8` |
| 21 | Chinese-CLIP-ViT-B/16 | 2 | 6 | 视觉/文本均原生 BF16，外置 EMBF v1，`b=1/4/8` |
| 22 | CLIP-ViT-L/14 | 2 | 6 | 视觉/文本均原生 BF16，外置 EMBF v1，`b=1/4/8` |
| 23 | CLIP-ViT-B/32 | 2 | 6 | 视觉/文本均原生 BF16，外置 EMBF v1，`b=1/4/8` |

## 输入与环境

使用非 root 的 `tpu-mlir:1.30.2-38` 容器，工具报告 `v1.30.2-20260831`。PPL JIT 需要可执行的临时目录，容器参数包含 `--tmpfs /tmp:rw,exec,mode=1777,size=8g`。以下是容器内的逻辑挂载点，复现时可替换为对应目录。只读输入和输出应放在不同路径。不要复用不同核宽或不同量化版本的工作目录。

| 挂载点 | 输入或用途 |
| --- | --- |
| `/job/tpu-mlir`、`/job/cv84x6-llm-server` | 两个仓库的工作树。FireRedASR2 编译入口位于服务仓。 |
| `/hf`、`/data/q359`、`/data/q36`、`/data/hh36` | 按顺序为 Qwen3.5-4B、9B、Qwen3.6 原版、Huihui R10 的本地 INT4 checkpoint。 |
| `/data/align/hf/RedHatAI-Qwen3.8-27B-INT4`、`/data/mc` | Qwen3.8 与 MiniCPM-V AWQ checkpoint。 |
| `/data/q4`、`/data/hh4` | 两套 Qwen4 对应的升级输入，须与各自基卷的配置、词表和外置表匹配。 |
| `/data/base2a`、`/data/align/deliverables`、`/data/base4` | 升级前的同核宽融合卷根目录，子目录见命令。保留 BModel、配置、清单、嵌入表及家族要求的 MTP、PLE 等文件。 |
| `/data/embed`、`/data/rag/{0,1,2}`、`/data/valen` | Qwen3-Embedding、Reranker、WeMM 0.9B、WeMM 3B、Valen 的 checkpoint。 |
| `/data/asr`、`/data/fire`、`/data/base2b/fireredasr2-aed` | Qwen3-ASR 的两个 checkpoint、FireRedASR2 ONNX 目录及其配套配置和词表。 |
| `/data/ocr`、`/data/vl` | PP-OCR det/rec ONNX、PP-DocLayoutV4 ONNX 与 PaddleOCR-VL checkpoint。 |
| `/job/deliverables`、`/scratch`、`/heavy` | 本次运行用的输出和工作目录。采用独立的 SSD 或足够大的 tmpfs。部分辅助模型输出也在临时挂载点内，退出容器前保存所需产物。 |

```sh
export TPUC_ROOT=/usr/local/lib/python3.10/dist-packages/tpu_mlir
export PYTHONPATH="/job/tpu-mlir/python:/job/tpu-mlir/python/llm:$TPUC_ROOT/python:$PYTHONPATH"
export LD_LIBRARY_PATH="$TPUC_ROOT/lib:$LD_LIBRARY_PATH"
export HOME=/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

使用 `cv84x6_kernels.jit_environment` 的入口会据 `TPUC_ROOT` 为子进程设置 PPL 路径，并为每个工作目录隔离 JIT 缓存。手动复现原始 `tpuc-opt` 命令或与旧导出器做对照时，在预加载内核前设置下列变量。1.30.2 的 `libppl_host` 在加载时即读取运行库路径。

```sh
export PPL_PROJECT_ROOT="$TPUC_ROOT/cross_toolchains/ppl_compile"
export PPL_RUNTIME_PATH="$PPL_PROJECT_ROOT/deps"
```

## 融合模型

第一项包含基卷、连续合批扩展和升级。第 2–8 项直接以表中准备好的旧融合卷执行无损升级。所有成品容量均为 131072，预填充长度为 4、16、64、256、512、1024、2048，升级后覆盖单路与 2–8 路解码。升级输出目录必须尚不存在。

### 1. Qwen3.5-4B

```sh
python3 -u -m llm.Qwen3_5Fused4Core --model_path /hf --out_dir /scratch/base4 \
  --num_core 4 -j 4 --model_name qwen3.5-4b-int4_w4bf16_seq131072_cv84x6_4core_fused4.bmodel

python3 -u -m llm.Qwen3_5Fused4Core --model_path /hf --out_dir /scratch/extend4 \
  --num_core 4 -j 3 --extend_decode /scratch/base4/qwen3.5-4b-int4_w4bf16_seq131072_cv84x6_4core_fused4.bmodel \
  --shift_build /scratch/base4

python3 -u -m llm.Qwen3_5Upgrade --checkpoint /hf --base /scratch/extend4 \
  --output /job/deliverables/q35final --scratch /scratch/run-q35final --num_core 4
```

要编译其他核宽，按同一顺序运行以下已验证的命令。将 `n` 设为 1 或 2，每次使用各自独立的基卷和扩展目录。

```sh
n=2
name="qwen3.5-4b-int4_w4bf16_seq131072_cv84x6_${n}core_fused4.bmodel"
python3 -u -m llm.Qwen3_5Fused4Core --model_path /hf --out_dir "/scratch/base$n" \
  --num_core "$n" -j 4 --model_name "$name"
python3 -u -m llm.Qwen3_5Fused4Core --model_path /hf --out_dir "/scratch/extend$n" \
  --num_core "$n" -j 3 --extend_decode "/scratch/base$n/$name" --shift_build "/scratch/base$n"
python3 -u -m llm.Qwen3_5Upgrade --checkpoint /hf --base "/scratch/extend$n" \
  --output "/job/deliverables/q35c$n" --scratch "/scratch/upgrade$n" --num_core "$n"
```

### 2. Qwen3.5-9B

```sh
python3 -u -m llm.Qwen3_5Upgrade --checkpoint /data/q359 --base /data/base2a/qwen3.5-9b-128k \
  --output /job/deliverables/q359v1 --scratch /scratch/run-q359v1 --num_core 4
```

### 3. Qwen3.6-35B-A3B

```sh
python3 -u -m llm.Qwen3_6MoeUpgrade --checkpoint /data/q36 --base /data/base2a/qwen3.6-35b-a3b-128k \
  --output /job/deliverables/q36v3 --scratch /scratch/run-q36v3 --num_core 4
```

### 4. Huihui Qwen3.6-35B-A3B R10

```sh
python3 -u -m llm.Qwen3_6MoeUpgrade --checkpoint /data/hh36 --base /data/base2a/huihui-qwen3.6-35b-a3b-128k-r10 \
  --output /job/deliverables/hh36v2 --scratch /scratch/run-hh36v2 --num_core 4
```

### 5. Qwen3.8-27B

```sh
python3 -u -m llm.Qwen3_8Upgrade --checkpoint /data/align/hf/RedHatAI-Qwen3.8-27B-INT4 \
  --base /data/align/deliverables/qwen3.8-27b-128k --output /job/deliverables/q38v2 \
  --scratch /scratch/run-q38v2 --num_core 4
```

### 6. MiniCPM-V 4.7-35B-A3B

```sh
python3 -u -m llm.MiniCPMV4_7Upgrade --checkpoint /data/mc --base /data/align/deliverables/minicpm-v-4.7-35b-a3b \
  --output /job/deliverables/mcv2 --scratch /heavy/run-mcv2 --num_core 4 \
  --jobs 1
```

单独重建 MiniCPM 的 2/4 路扩展时，`--base_parts` 指向原始 shifted BModel 部件，`--base_layouts` 包含 `shift_head/dec` 和各层段的 `w64` 地址布局。下面使用了与基卷配套的 `flatc` 1.10.0。产物为升级前的 204 网络卷。

```sh
python3 -u -m llm.MiniCPMV4_7Fused4Core --model_path /data/mc --num_core 4 \
  --capacity 131072 --lm_head_quantize BF16 --extend_decode /data/align/build/mc47_parts/minicpm-v-4.7-35b-a3b_w4bf16_seq131072_cv84x6_4core_fused.bmodel \
  --base_parts /data/align/build/mc47_parts --base_layouts /data/align/build/mc47_parts \
  --flatc /job/tmp/flatc --out_dir /heavy/mcCB4
```

### 7. Qwen4-35B-A3B

```sh
python3 -u -m llm.Qwen4Upgrade --checkpoint /data/q4 --base /data/base4/qwen4-35b-a3b-128k \
  --output /job/deliverables/q4v2 --scratch /heavy/run-q4v2 --num_core 4 \
  --jobs 2
```

### 8. Huihui Qwen4-35B-A3B

```sh
python3 -u -m llm.Qwen4Upgrade --checkpoint /data/hh4 --base /data/base4/huihui-qwen4-35b-a3b-128k \
  --output /job/deliverables/hh4v1 --scratch /heavy/run-hh4v1 --num_core 4 \
  --jobs 2
```

## 辅助模型

以下命令从 checkpoint 或 ONNX 构建。输出目录可以预先创建，但必须为空。清单中的 `model` 指向主文件，`parts` 列出同组附属 BModel。服务侧还需要与模型匹配的分词器、字典和配置。`--package-dir` 用于 FireRedASR2 随包写入对应资产。

### 9. Qwen3-Embedding-0.6B

```sh
mkdir -p /scratch/aux-embed-c4-d
python3 -u -m llm.Qwen3EmbedFused4Core /data/embed /scratch/aux-embed-c4-d \
  --quantize BF16 --workers 2 --num_core 4
```

### 10. Qwen3-Reranker-0.6B

```sh
mkdir -p /heavy/aux-rank-c4-f
python3 -u -m llm.Qwen3RerankerFused4Core /data/rag/0 /heavy/aux-rank-c4-f \
  --quantize BF16 --workers 2 --num_core 4
```

### 11. WeMM-Embedding-Omni-0.9B

```sh
mkdir -p /heavy/aux-w09-c4-f
python3 -u -m llm.WeMMOmniFused4Core /data/rag/1 /heavy/aux-w09-c4-f --quantize F16 \
  --workers 2 --num_core 4
```

### 12. WeMM-Embedding-Omni-3B

```sh
mkdir -p /heavy/aux-w3-c4-f
python3 -u -m llm.WeMMOmniFused4Core /data/rag/2 /heavy/aux-w3-c4-f --quantize BF16 \
  --workers 2 --num_core 4
```

### 13. Valen-Decision-1.5-0.8B

```sh
mkdir -p /heavy/aux-valen-c4-f
python3 -u -m llm.ValenFused4Core /data/valen /heavy/aux-valen-c4-f --quantize BF16 \
  --workers 2 --num_core 4
```

本次 Valen 编译输入为已经拆出决策头的骨干模型，`model.safetensors` 只包含 `model.*` 权重。将同一版本的 CPU 决策头只读挂载到 `/data/valen-heads.npz`，并使用 Valen 自己的分词器。下列命令准备的两个文件与旧卷 SHA-256 一致，决策头含 51 个张量。

```sh
mkdir -p /heavy/aux-valen-c4-f/config
cp /data/valen-heads.npz /heavy/aux-valen-c4-f/heads.npz
cp /data/valen/tokenizer.json /heavy/aux-valen-c4-f/config/tokenizer.json
```

### 14. Qwen3-ASR-0.6B

```sh
mkdir -p /heavy/aux-a06-c4-f
python3 -u -m llm.Qwen3AsrFused4Core --checkpoint /data/asr/Qwen3-ASR-0.6B \
  --output /heavy/aux-a06-c4-f/qwen3-asr-0.6b_bf16_4core_static.bmodel --work /heavy/w-aux-a06-c4-f \
  --encoder BF16 --decoder BF16 --group-size 128 --workers 2 --num_core 4
```

### 15. Qwen3-ASR-1.7B

```sh
mkdir -p /heavy/aux-a17-c4-f
python3 -u -m llm.Qwen3AsrFused4Core --checkpoint /data/asr/Qwen3-ASR-1.7B \
  --output /heavy/aux-a17-c4-f/qwen3-asr-1.7b_bf16_4core_static.bmodel --work /heavy/w-aux-a17-c4-f \
  --encoder BF16 --decoder BF16 --group-size 128 --workers 2 --num_core 4
```

### 16. FireRedASR2-AED

```sh
mkdir -p /heavy/aux-fire-c4-f
python3 -u /job/cv84x6-llm-server/tools/fireredasr2/compile_bmodel.py --onnx-dir /data/fire \
  --build-dir /heavy/w-aux-fire-c4-f --out-bmodel /heavy/aux-fire-c4-f/fireredasr2-aed_bf16_buckets5-30s_bm1684x2_4core_static.bmodel \
  --package-dir /heavy/aux-fire-c4-f --assets-dir /data/base2b/fireredasr2-aed \
  --chip bm1684x2 --addr-mode io_tag --enc-quantize BF16 --cross-kv-quantize BF16 \
  --dec-quantize BF16 --jobs 2 --num_core 4
```

### 17. PP-OCRv6 Medium + PP-DocLayoutV4

```sh
mkdir -p /heavy/aux-ocr-c4-f
python3 -u -m llm.PPOCRv6 /data/ocr/ppocrv6_medium_det.onnx /data/ocr/ppocrv6_medium_rec.onnx \
  /data/vl/PP-DocLayoutV4_onnx/inference.onnx /heavy/aux-ocr-c4-f --precision F16 \
  --layout-precision BF16 --num_core 4
```

### 18. PaddleOCR-VL-1.8

```sh
mkdir -p /heavy/aux-vl-c4-f
python3 -u -m llm.PaddleOCRVL18 /data/vl/PaddleOCR-VL-1.8 /heavy/aux-vl-c4-f \
  --prefill BF16 --decoder BF16 --vision BF16 --workers 2 --num_core 4
```

### 19–23. CLIP / Chinese-CLIP / SigLIP 2 双塔家族（5 款统一入口）

五款模型共用 `python3 -u -m llm.ClipFused4Core`，均导出 `vision_encoder` + `text_encoder` 共 2 个网络、6 个权重共享静态档位（`b=1,4,8`），外置无损 `EMBF v1` 词嵌入表 `embed_bf16.bin`，并内置 `audit_bmodel()` 校验 `dynamic=0`、`addr_mode=2`、`host_mem=0` 与多批 Coeff `CheckCode` 100% 一致。切换 `--num_core 1` 或 `--num_core 2` 即可编译 1 核 / 2 核静态卷；工作临时目录 `--scratch` 请指向 NVMe SSD 或 `/tmp`（tmpfs）。

```sh
# 19. google/siglip2-base-patch16-224
python3 -u -m llm.ClipFused4Core /data/clip/siglip2-base-patch16-224 /job/deliverables/siglip2-base-patch16-224 \
  --num_core 4 --batches 1,4,8 --workers 3 --scratch /tmp

# 20. google/siglip2-so400m-patch14-384
python3 -u -m llm.ClipFused4Core /data/clip/siglip2-so400m-patch14-384 /job/deliverables/siglip2-so400m-patch14-384 \
  --num_core 4 --batches 1,4,8 --workers 3 --scratch /tmp

# 21. OFA-Sys/chinese-clip-vit-base-patch16
python3 -u -m llm.ClipFused4Core /data/clip/chinese-clip-vit-base-patch16 /job/deliverables/chinese-clip-vit-base-patch16 \
  --num_core 4 --batches 1,4,8 --workers 3 --scratch /tmp

# 22. openai/clip-vit-large-patch14
python3 -u -m llm.ClipFused4Core /data/clip/clip-vit-large-patch14 /job/deliverables/clip-vit-large-patch14 \
  --num_core 4 --batches 1,4,8 --workers 3 --scratch /tmp

# 23. openai/clip-vit-base-patch32
python3 -u -m llm.ClipFused4Core /data/clip/clip-vit-base-patch32 /job/deliverables/clip-vit-base-patch32 \
  --num_core 4 --batches 1,4,8 --workers 3 --scratch /tmp
```

## 检查产物

1. 逐文件核对 `model-manifest.json` 与 `model_tool --info`。验证每个档位静态、`addr mode: 2`、host memory 为 0、`core num` 与声明一致。旧 Qwen4 视觉图例外见首段。
2. 对升级卷复核 `audit` 中的 profile、权重哈希和完整清单。对于没有审计目录的辅助模型，按输入形状、输出签名、BDC/GDMA 和权重分开比对。
3. PP-OCR 识别图按批宽与图像宽度对齐档位，避免把阶段顺序变化误报为接口变化。PaddleOCR-VL 旧查表图含单核短输入档位，新卷的长短两档按声明的核宽生成。WeMM 与 Valen 还需核对模型外的分词器、嵌入表或决策头。
4. 在目标板上按实际物理放置验证。`--num_core` 只决定编译宽度，`core_list` 由服务在加载时指定。新模型接入和测试入口见[静态图接入与核宽契约](CV84X6.md)。
