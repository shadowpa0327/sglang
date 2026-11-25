#!/usr/bin/env bash
# Inkling-2-Mini with DSpark (the checkpoint's bundled MTP draft) on one GB200 node, from this worktree (sglang main +
# the sharar port + sgl-project/sglang#51926). Builds the env (envs/sglang-main, this tree's python/ package) and
# downloads the checkpoint when missing (the GSM8K client runs in the old env: an HTTP client that reads parquet), then serves the cookbook's GB300 DSpark recipe (TP4 / EP4), runs smoke
# prompts and GSM8K 100, and stops. Usage: sbatch inkling_dspark.sbatch   Env: SPEC (DSPARK, or none for plain decode)
#SBATCH -J inkling-dspark
#SBATCH -p beta
#SBATCH --qos=priority
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=144
#SBATCH -t 4:00:00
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

echo "[$(date -Is)] env: $ENV"
if [ ! -x $ENV/bin/python ] || ! $ENV/bin/python -c "import sglang, torch" 2>/dev/null; then
  ~/.local/bin/uv venv -q -p 3.12 $ENV || exit 1
  VIRTUAL_ENV=$ENV ~/.local/bin/uv pip install --prerelease=allow -e "$WT/python" > $LOGS/inkling_env_${SLURM_JOB_ID}.log 2>&1 \
    || { echo "env install failed"; tail -30 $LOGS/inkling_env_${SLURM_JOB_ID}.log; exit 1; }
fi
$ENV/bin/python -c "import torch, sglang, importlib.metadata as m; print('torch', torch.__version__, '| sglang from', sglang.__file__, '| sglang-kernel', m.version('sglang-kernel'), '| flashinfer', m.version('flashinfer-python'))"
# the pip CUDA toolkit for JIT builds (as env_gb200.sh does for the old env)
export CUDA_HOME=$ENV/lib/python3.12/site-packages/nvidia/cu13 PATH=$ENV/lib/python3.12/site-packages/nvidia/cu13/bin:$PATH
[ -d $CUDA_HOME/lib ] && [ ! -e $CUDA_HOME/lib64 ] && ln -sfn lib $CUDA_HOME/lib64

echo "[$(date -Is)] checkpoint: $MODEL"
CKPT=$(HF_HUB_OFFLINE=0 $ENV/bin/python -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL', max_workers=16))" 2>$LOGS/inkling_download_${SLURM_JOB_ID}.log | tail -1)
[ -d "$CKPT" ] || { echo "download failed"; tail -20 $LOGS/inkling_download_${SLURM_JOB_ID}.log; exit 1; }
echo "checkpoint at $CKPT ($(du -shL $CKPT | cut -f1))"
export HF_HUB_OFFLINE=1

SPEC_ARGS=(--speculative-algorithm ${SPEC:-DSPARK}); [ "${SPEC:-DSPARK}" = none ] && SPEC_ARGS=()
log=$LOGS/inkling_dspark_server_${SLURM_JOB_ID}.log
echo "[$(date -Is)] serving (${SPEC:-DSPARK}) log $log"
CUDA_VISIBLE_DEVICES=0,1,2,3 setsid $ENV/bin/python -m sglang.launch_server --model-path "$CKPT" \
  --tp 4 --ep 4 --attention-backend fa4 --bf16-gemm-backend torch --dtype bfloat16 --page-size 128 \
  "${SPEC_ARGS[@]}" --context-length 131072 --max-running-requests 64 --grammar-backend xgrammar \
  --enable-multimodal --reasoning-parser inkling --tool-call-parser inkling2 --served-model-name inkling-2-mini \
  --host 127.0.0.1 --port $port > $log 2>&1 &
pid=$!
until [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$port/health)" = 200 ]; do
  kill -0 $pid 2>/dev/null || { echo "server died"; grep -v "Ignore import" $log | tail -40; exit 1; }; sleep 15; done
echo "[$(date -Is)] ready"
curl -s http://127.0.0.1:$port/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"x","messages":[{"role":"user","content":"Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May? Reply with just the number."}],"max_tokens":2048,"temperature":0}' \
  | $ENV/bin/python -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; print('smoke:', repr((m.get('content') or '')[-200:]), '| reasoning chars', len(m.get('reasoning_content') or ''))"
HF_HUB=$S/hf_home/hub $S/envs/sglang-sharar/bin/python -I $HOME/sglang/sharar_port/scripts/gsm8k_quick.py http://127.0.0.1:$port 100 $HOME/sglang/sharar_port/results/gsm8k_inkling_${SPEC:-DSPARK}_${SLURM_JOB_ID}.json
grep -oE "accept len: [0-9.]+|accept_len[^,]{0,20}" $log | tail -3
kill -TERM -- -$pid 2>/dev/null; wait $pid 2>/dev/null
echo "[$(date -Is)] done"
