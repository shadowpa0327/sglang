#!/usr/bin/env bash
# Inkling-2-Mini with DSpark (the checkpoint's bundled MTP draft) on one GB200 node, from this worktree (sglang main +
# the sharar port + sgl-project/sglang#51926). Builds the env (envs/sglang-main, this tree's python/ package) and
# downloads the checkpoint when missing (the GSM8K client runs in the old env: an HTTP client that reads parquet), then serves the cookbook's GB300 DSpark recipe (TP4 / EP4), runs smoke
# prompts, GSM8K 100, a thinking probe and GPQA Diamond (sharar-eval, 3 seeds, cap 120K), and stops. Text only. Usage: sbatch inkling_dspark.sbatch   Env: SPEC (DSPARK, or none for plain decode)
#SBATCH -J inkling-dspark
#SBATCH -p beta
#SBATCH --qos=priority
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=144
#SBATCH -t 1-00:00:00
#SBATCH -o /mnt/home/cchang/sglang/sharar_port/logs/inkling_dspark_%j.out
set -o pipefail
S=/ddn/scratch/cornell/cchang
WT=$S/sglang-main
ENV=$S/envs/sglang-main
LOGS=$HOME/sglang/sharar_port/logs
export UV_CACHE_DIR=$S/uv_cache UV_LINK_MODE=copy HF_HOME=$S/hf_home HF_HUB_DISABLE_PROGRESS_BARS=1
export XDG_CACHE_HOME=$S/cache TRITON_CACHE_DIR=$S/triton_cache TORCH_EXTENSIONS_DIR=$S/torch_extensions
MODEL=thinkingmachines/Inkling-2-Mini
port=30500

echo "[$(date -Is)] node $(hostname); GPUs before anything starts:"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader
echo "[$(date -Is)] env: $ENV"
if [ ! -x $ENV/bin/python ] || ! $ENV/bin/python -c "import sglang, torch" 2>/dev/null; then
  ~/.local/bin/uv venv -q -p 3.12 $ENV || exit 1
  # no Rust toolchain here: build without the Rust extensions (gRPC, the Rust server, multimodal processors); text only
  SGLANG_BUILD_RUST_EXTS=none VIRTUAL_ENV=$ENV ~/.local/bin/uv pip install --prerelease=allow -e "$WT/python" > $LOGS/inkling_env_${SLURM_JOB_ID}.log 2>&1 \
    || { echo "env install failed"; tail -30 $LOGS/inkling_env_${SLURM_JOB_ID}.log; exit 1; }
  # the JIT compiler must match the CUDA 13.0 runtime headers (FlashInfer: "CUDA compiler and CUDA toolkit headers are
  # incompatible" with the 13.5 nvcc the resolver picks)
  VIRTUAL_ENV=$ENV ~/.local/bin/uv pip install "nvidia-cuda-nvcc==13.0.*" "nvidia-cuda-crt==13.0.*" "nvidia-nvvm==13.0.*" \
    "nvidia-cuda-cccl==13.0.*" >> $LOGS/inkling_env_${SLURM_JOB_ID}.log 2>&1
fi
$ENV/bin/python -c "import torch, sglang, importlib.metadata as m; print('torch', torch.__version__, '| sglang from', sglang.__file__, '| sglang-kernel', m.version('sglang-kernel'), '| flashinfer', m.version('flashinfer-python'))"
# the pip CUDA toolkit for JIT builds (as env_gb200.sh does for the old env)
export CUDA_HOME=$ENV/lib/python3.12/site-packages/nvidia/cu13 PATH=$ENV/bin:$ENV/lib/python3.12/site-packages/nvidia/cu13/bin:$PATH  # $ENV/bin: ninja for the JIT kernels
[ -d $CUDA_HOME/lib ] && [ ! -e $CUDA_HOME/lib64 ] && ln -sfn lib $CUDA_HOME/lib64
# the JIT kernels link -lcudart; the pip CUDA runtime ships only libcudart.so.13
[ -e $CUDA_HOME/lib/libcudart.so ] || ln -s libcudart.so.13 $CUDA_HOME/lib/libcudart.so

echo "[$(date -Is)] checkpoint: $MODEL"
CKPT=$(HF_HUB_OFFLINE=0 $ENV/bin/python -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL', max_workers=16))" 2>$LOGS/inkling_download_${SLURM_JOB_ID}.log | tail -1)
[ -d "$CKPT" ] || { echo "download failed"; tail -20 $LOGS/inkling_download_${SLURM_JOB_ID}.log; exit 1; }
echo "checkpoint at $CKPT ($(du -shL $CKPT | cut -f1))"
export HF_HUB_OFFLINE=1 SGLANG_RUST_BUILD_MODE=never  # never try to compile a Rust extension at runtime
echo "chat template thinking switches: $(grep -o -E 'enable_thinking|thinking[a-z_]*|reasoning_effort' $CKPT/chat_template.jinja $CKPT/tokenizer_config.json 2>/dev/null | sort | uniq -c | tr '\n' ' ')"
python3 -c "import json;print('generation_config:', json.load(open('$CKPT/generation_config.json')))" 2>/dev/null

SPEC_ARGS=(--speculative-algorithm ${SPEC:-DSPARK}); [ "${SPEC:-DSPARK}" = none ] && SPEC_ARGS=()
log=$LOGS/inkling_dspark_server_${SLURM_JOB_ID}.log
echo "[$(date -Is)] serving (${SPEC:-DSPARK}) log $log"
CUDA_VISIBLE_DEVICES=0,1,2,3 setsid $ENV/bin/python -m sglang.launch_server --model-path "$CKPT" \
  --tp 4 --ep 4 --attention-backend fa4 --bf16-gemm-backend torch --dtype bfloat16 --page-size 128 \
  "${SPEC_ARGS[@]}" --context-length 131072 --max-running-requests 64 --grammar-backend xgrammar \
  --reasoning-parser inkling --tool-call-parser inkling2 --served-model-name inkling-2-mini \
  --host 127.0.0.1 --port $port > $log 2>&1 &
pid=$!
until [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$port/health)" = 200 ]; do
  kill -0 $pid 2>/dev/null || { echo "server died"; grep -v "Ignore import" $log | tail -40; exit 1; }; sleep 15; done
echo "[$(date -Is)] ready"
curl -s http://127.0.0.1:$port/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"x","messages":[{"role":"user","content":"Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May? Reply with just the number."}],"max_tokens":2048,"temperature":0}' \
  | $ENV/bin/python -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; print('smoke:', repr((m.get('content') or '')[-200:]), '| reasoning chars', len(m.get('reasoning_content') or ''))"
HF_HUB=$S/hf_home/hub $S/envs/sglang-sharar/bin/python -I $HOME/sglang/sharar_port/scripts/gsm8k_quick.py http://127.0.0.1:$port 100 $HOME/sglang/sharar_port/results/gsm8k_inkling_${SPEC:-DSPARK}_${SLURM_JOB_ID}.json
grep -oE "accept len: [0-9.]+|accept_len[^,]{0,20}" $log | tail -3
# Inkling's thinking switch is reasoning_effort (template default 0.9; xhigh = 0.99): does the reasoning come back separated?
curl -s http://127.0.0.1:$port/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"x","messages":[{"role":"user","content":"What is 17*23? Think it through."}],"max_tokens":4096,"temperature":1.0,"chat_template_kwargs":{"reasoning_effort":"xhigh"}}' \
  | $ENV/bin/python -c "import json,sys; c=json.load(sys.stdin); m=c['choices'][0]['message']; print('thinking probe: reasoning chars', len(m.get('reasoning_content') or ''), '| answer', repr((m.get('content') or '')[-120:]), '| tokens', c['usage']['completion_tokens'])"
# GPQA Diamond as Thinking Machines evaluates Inkling: temperature 1.0 only (the checkpoint's generation_config: no top-p,
# no top-k), reasoning effort 0.99 (xhigh); sharar-eval, cap 120K inside the 131,072 context, seeds in parallel
EVAL=$S/sharar-eval RUNS=$S/sharar_port/runs_inkling; mkdir -p $RUNS
for seed in ${SEEDS:-0 1 2}; do
  tag=ik-${SPEC:-dspark}-g120k-s$seed
  (cd $EVAL && SHARAR_RESULTS=$S/sharar_results VIRTUAL_ENV= ~/.local/bin/uv run --frozen sharar-eval run --url http://127.0.0.1:$port \
    --plain --model inkling-2-mini --label $tag --tasks gpqa --thinking --reasoning-effort xhigh --temperature 1.0 \
    --top-p 1 --top-k 0 --seed $seed --max-tokens 122880 \
    --concurrency 16 --engine "sglang main+#51926+sharar-port@$(git -C $WT rev-parse --short HEAD) gb200 ${SPEC:-DSPARK}" \
    --out $RUNS/$tag > $LOGS/eval_${tag}_${SLURM_JOB_ID}.log 2>&1; echo "[$(date -Is)] $tag rc=$? $(tail -2 $LOGS/eval_${tag}_${SLURM_JOB_ID}.log | tr '\n' ' ' | cut -c1-220)") &
done
wait
kill -TERM -- -$pid 2>/dev/null; wait $pid 2>/dev/null
echo "[$(date -Is)] done"
