#!/usr/bin/env bash
# inkling_serve.sh <gpus> <port> [extra sglang args...]: Inkling-2-Mini from this worktree (sglang main + the sharar port
# + sgl-project/sglang#51926) in env envs/sglang-main, text only. TP = number of GPUs (TP1 on one GB200: the cookbook's
# single-GPU DSpark recipe; TP4: its GB300 recipe). Env: SPEC (DSPARK default, none: plain decode), CTX (131072),
# MAXRUN (16), MODEL_DIR (default: the cached snapshot), WT (the sglang tree to run; default sglang-main, ahead of the
# env's editable install), MOE (expert sharing keep:per_request:budget), RELAX (relaxed acceptance top-k:margin[:soft s];
# k huge and margin inf with s: the soft rule on every draft), TRUNK (fp8: sharar's FP8 trunk, the target's attention
# projections; TRUNK_CHECK=1 compares each with BF16 at attach), TWIST (1: RELAX's gate and s twist the target law before an
# exact verification instead of scaling the coins, sharar issue #373).
# W3 (a Hibana W3 checkpoint directory: yemara/Inkling-2-Mini-hibana-w3) serves its 3-bit copies; W3_PARTS all (default),
# experts or attn; W3_CHECK=1 checks every copy at attach (kernel vs its torch reference, 3-bit vs the checkpoint).
S=/ddn/scratch/cornell/cchang
WT=${WT:-$S/sglang-main}
ENV=$S/envs/sglang-main
gpus=$1; port=$2; shift 2
export HF_HOME=$S/hf_home HF_HUB_OFFLINE=1 SGLANG_RUST_BUILD_MODE=never PYTHONPATH=$WT/python${PYTHONPATH:+:$PYTHONPATH}
# only what this run asks for: nothing inherited from the submitting shell
unset SGLANG_SHARAR_W3 SGLANG_SHARAR_W3_TRUNK SGLANG_SHARAR_W3_EXPERTS SGLANG_SHARAR_W3_CHECK SGLANG_SHARAR_W3_REVISION
unset SGLANG_SHARAR_MOE SGLANG_DFLASH_RELAXED_TOP_K SGLANG_DFLASH_RELAXED_MARGIN SGLANG_DFLASH_RELAXED_SOFT SGLANG_SHARAR_TRUNK SGLANG_SHARAR_TRUNK_CHECK SGLANG_DFLASH_RELAXED_TWIST
[ -n "$MOE" ] && export SGLANG_SHARAR_MOE=$MOE
[ -n "$TRUNK" ] && export SGLANG_SHARAR_TRUNK=$TRUNK
[ -n "$TRUNK_CHECK" ] && export SGLANG_SHARAR_TRUNK_CHECK=$TRUNK_CHECK
[ "$TWIST" = 1 ] && export SGLANG_DFLASH_RELAXED_TWIST=1
if [ -n "$W3" ]; then
  [ -f "$W3/manifest.json" ] || { echo "W3=$W3: no manifest.json"; exit 1; }
  export SGLANG_SHARAR_W3=$W3 SGLANG_SHARAR_W3_REVISION=c9d028302cd0f035fdf8e7e91f089a4ce94d2195
  case ${W3_PARTS:-all} in all) ;; experts) export SGLANG_SHARAR_W3_TRUNK=0 ;; attn) export SGLANG_SHARAR_W3_EXPERTS=0 ;;
    *) echo "W3_PARTS=$W3_PARTS: all, experts or attn"; exit 1 ;; esac
  [ "$W3_CHECK" = 1 ] && export SGLANG_SHARAR_W3_CHECK=1
fi
if [ -n "$RELAX" ]; then IFS=: read -r rk rm rs <<< "$RELAX"
  export SGLANG_DFLASH_RELAXED_TOP_K=$rk SGLANG_DFLASH_RELAXED_MARGIN=$rm; [ -n "$rs" ] && export SGLANG_DFLASH_RELAXED_SOFT=$rs; fi
export XDG_CACHE_HOME=$S/cache TRITON_CACHE_DIR=$S/triton_cache TORCH_EXTENSIONS_DIR=$S/torch_extensions
export CUDA_HOME=$ENV/lib/python3.12/site-packages/nvidia/cu13
export PATH=$ENV/bin:$CUDA_HOME/bin:$PATH  # $ENV/bin: ninja for the JIT kernels
[ -d $CUDA_HOME/lib ] && [ ! -e $CUDA_HOME/lib64 ] && ln -sfn lib $CUDA_HOME/lib64
# the JIT kernels link -lcudart; the pip CUDA runtime ships only libcudart.so.13
[ -e $CUDA_HOME/lib/libcudart.so ] || ln -s libcudart.so.13 $CUDA_HOME/lib/libcudart.so
MODEL_DIR=${MODEL_DIR:-$(ls -d $S/hf_home/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/* | head -1)}
TP=$(( $(echo $gpus | tr -cd , | wc -c) + 1 ))
SPEC_ARGS=(--speculative-algorithm ${SPEC:-DSPARK})
[ "${SPEC:-DSPARK}" = none ] && SPEC_ARGS=()
[ "${SPEC:-DSPARK}" = DSPARK ] && [ $TP = 1 ] && SPEC_ARGS+=(--speculative-num-draft-tokens 8)  # the single-GPU recipe
[ $TP -gt 1 ] && EXTRA_TP=(--ep $TP --bf16-gemm-backend torch) || EXTRA_TP=()
# expert sharing: a decode / verify graph for every batch size, so no padded rows join a call's expert set
GRAPH_BS=(); [ -n "$MOE" ] && [[ " $* " != *" --disable-decode-cuda-graph "* ]] && GRAPH_BS=(--cuda-graph-bs-decode $(seq 1 ${MAXRUN:-16}))
echo "inkling_serve: WT=$WT SPEC=${SPEC:-DSPARK} SGLANG_SHARAR_MOE=${SGLANG_SHARAR_MOE:-unset} RELAXED=${SGLANG_DFLASH_RELAXED_TOP_K:-unset}:${SGLANG_DFLASH_RELAXED_MARGIN:-unset}:${SGLANG_DFLASH_RELAXED_SOFT:-unset} graph_bs=${GRAPH_BS[*]:-default} trunk=${SGLANG_SHARAR_TRUNK:-bf16} twist=${SGLANG_DFLASH_RELAXED_TWIST:-0} w3=${SGLANG_SHARAR_W3:-none}:${W3_PARTS:-all}"
CUDA_VISIBLE_DEVICES=$gpus exec $ENV/bin/python -m sglang.launch_server --model-path "$MODEL_DIR" \
  --tp $TP "${EXTRA_TP[@]}" --attention-backend fa4 --dtype bfloat16 --page-size 128 "${SPEC_ARGS[@]}" \
  --context-length ${CTX:-131072} --max-running-requests ${MAXRUN:-16} --grammar-backend xgrammar \
  --reasoning-parser inkling --tool-call-parser inkling2 --served-model-name inkling-2-mini \
  --host 127.0.0.1 --port $port "${GRAPH_BS[@]}" "$@"
