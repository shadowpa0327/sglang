# Inkling-2-Mini on Hibana's W3 checkpoint (SGLang port, GB200)

Serves `thinkingmachines/Inkling-2-Mini` (revision `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`) with the 3-bit copies of
[`yemara/Inkling-2-Mini-hibana-w3`](https://huggingface.co/yemara/Inkling-2-Mini-hibana-w3) (revision `97a6095`), and
measures its accuracy against the release checkpoint, alone and with relaxed verification and expert sharing.

## What is 3-bit, and when

| Part | Release checkpoint | W3 |
|---|---|---|
| Routed experts, all 24 layers | NVFP4 (layers 0-19) / MXFP8 (20-23) | 3-bit, **every call** (prefill too); the NVFP4 / MXFP8 experts are released |
| Attention q, k, v, gate (`qkvr`) and o (`wo_ud`) | BF16 | 3-bit in **decode and target-verify forwards only**; prefill keeps BF16 |
| Relative-position (`wr_du`) and sink (`attn_sink_proj`) rows of `qkvr`, embedding, head, router, norms | BF16 | BF16 (unchanged) |

Activations into the 3-bit kernels are E4M3 with one scale per row and 32-group (the input `x` and the experts'
intermediate `h`). Expert activation: `h = bf16(4 tanh(g/4) * sigmoid(g) * 25 tanh(u/25))` on BF16-rounded gate and up.
The routing weights multiply each expert's fc2 output in the combine (FP32). TP1 / EP1 only.

## Code

- `python/sglang/srt/layers/quantization/sharar_w3/w3_gemm.cu`: `InklingShape` (H 2304, I 1152, top 8, fc1 rows in the
  checkpoint's 16 up / 16 gate blocks) with the softcapped SwiGLU epilogue (`S::act`).
- `python/sglang/srt/layers/quantization/sharar_w3/attach.py` `attach_inkling`: `InklingW3Experts` (replaces
  `Inkling2Experts.forward` with `w3_moe`), `InklingQkvrW3` (q k v gate from the 3-bit copy, relative and sink rows from
  BF16, joined in SGLang's segment order), `W3Method` on `wo_ud` (decode / verify only), attach checks.
- `BudgetSigmoidGate` (expert sharing): with the 3-bit experts a row's unfilled slots name no expert (`repeat` off, as
  Flash-Next's `BudgetTopK`); repeats would put up to rows x 8 pairs on one expert, past the <= 16-row kernel's one tile.
- `python/sglang/srt/model_executor/model_runner.py` `_attach_sharar_w3`: arch `inkling2`, after weight load and before
  the KV pool is sized and the graphs are captured.

| Variable | Effect |
|---|---|
| `SGLANG_SHARAR_W3=<dir>` | the W3 checkpoint directory (`manifest.json`) |
| `SGLANG_SHARAR_W3_TRUNK=0` | no 3-bit attention (experts only) |
| `SGLANG_SHARAR_W3_EXPERTS=0` | no 3-bit experts (attention only) |
| `SGLANG_SHARAR_W3_REVISION=<rev>` | refuse a checkpoint calibrated for another base revision |
| `SGLANG_SHARAR_W3_CHECK=1` | at attach: the expert kernel against its torch reference on the dequantized 3-bit weights (must agree within 3%), and every 3-bit copy against the checkpoint's own weights on random inputs (a wrong row order or activation gives about 1 or more) |

`sharar_port/scripts/inkling_serve.sh` takes `W3=<dir>`, `W3_PARTS=all|experts|attn`, `W3_CHECK=1` beside `SPEC`,
`RELAX` (`K:M:s`) and `MOE` (`keep:per_request:budget`).

## Differences from `sharar-inkling` (@8d4dcbf, the H100 port behind the model card)

| | `sharar-inkling` | this branch |
|---|---|---|
| Expert kernel and epilogue | `InklingShape`, softcapped SwiGLU | same arithmetic |
| Checkpoint fc1 rows | read as stored | same |
| 3-bit attention | decode / verify, **and any call of <= 128 rows** (sharar's call-size rule) | decode / verify only (the model card: "prefill keeps the BF16 weights") |
| `SGLANG_SHARAR_W3_ALLROWS` (3-bit attention at every call size, teacher-forced scoring) | yes | no |
| FP8 attention / head from a v2 checkpoint (`attn.qkvg_fp8`, `attn.o_fp8`, `lm_head_fp8`) | yes | no (no public v2 checkpoint) |
| Expert sharing with the 3-bit experts | not wired | `BudgetSigmoidGate`, repeat off |
| Hook | `ModelRunner.__init__` after `load_model` | `load_model`, before kernel precompile |

## Evaluation protocol

| | This branch | Model card (`sharar-inkling`, H100) |
|---|---|---|
| Hardware, parallelism | GB200, TP1 / EP1, `--attention-backend fa4 --page-size 128` | H100, TP1 / EP1, same flags |
| Decoding | DSpark drafter (8 draft tokens), exact verification unless an arm says otherwise; 16 live requests a server | not stated |
| Sampling | temperature 1.0, top-p 1, top-k 0, reasoning effort xhigh (0.99) | effort xhigh; temperature stated for HLE only |
| GPQA Diamond | 198 questions x 3 seeds, 192K output cap (196,608 tokens), context 262,144 | 198 x 2 samples, 64K cap, options shuffled per sample |
| LiveCodeBench v6 | `lcb_v6_2408_2505`: 454 problems (2024-08 to 2025-05) x 3 seeds, 192K cap | 131 problems from 2025-02, 64K cap, official prompt / extraction / grader |
| Harness | sharar-eval @3810853 | not stated |
| Comparison | every arm against the release checkpoint on the same build, paired by problem (per-problem pass rate over runs), 95% bootstrap over problems (4,000 resamples, `numpy.random.default_rng(0)`) | paired per question |

Arms: weights (release, W3, W3 experts only, W3 attention only) x decode technique (exact, gated soft relax 3:2.0
s 0.25, sharing 4:12:48, both).

## Reproduce

```bash
# gate (test queue, 2 GPUs): attach checks, decode coverage 48/48, sharing live, GSM8K greedy + sampled vs the release
RELAX=3:2.0:0.25 MOE=4:12:48 sbatch -t 1:00:00 sharar_port/scripts/inkling_w3_check.sbatch
# sweep: one node, four TP1 servers taking units <drafter>/<relax>/<moe>/<seed>/<w3: none|all|experts|attn>/<task>
MAXTOK=196608 CTX=262144 sbatch sharar_port/scripts/inkling_w3_sweep.sbatch \
  dspark/exact/none/0/none/gpqa dspark/exact/none/0/all/gpqa dspark/3:2.0:0.25/4:12:48/0/all/lcb_v6_2408_2505 ...
# analysis: per arm, against the release exact and against the release with the same technique -> summary/w3_paired.csv
python sharar_port/scripts/inkling_w3_paired.py
# every Inkling lossy study in one table -> summary/all_lossy.csv
python sharar_port/scripts/inkling_all_lossy.py
```
