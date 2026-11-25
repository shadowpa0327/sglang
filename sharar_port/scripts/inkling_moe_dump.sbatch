#!/usr/bin/env bash
# Measurement for the Inkling-2-Mini expert-sharing grid: router logits of live GPQA verify forwards, replayed offline
# through each sharing setting (distinct experts a call reads, routing weight each token keeps). One GPU per
# drafter x batch (DSpark / DFlash2 at 4 and 16 live requests), eager (CUDA graphs replay no Python, so no dump: decode and prefill graphs off), sharing
# at the no-op 4:64:128 so the routing is the baseline's. Dumps: sharar_port/moe_dump/<drafter>_b<B>/.
# Usage: sbatch inkling_moe_dump.sbatch   Env: MINUTES (15 of traffic), EVERY (dump every Nth forward, 20), MEASURE
# (drafter:batch pairs, default "dspark:4 dspark:16 dflash2:4 dflash2:16")
#SBATCH -J ik-moe-dump
#SBATCH -p beta_test
#SBATCH --qos=test
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=144
#SBATCH -t 1:30:00
#SBATCH --no-requeue
#SBATCH -o /mnt/home/cchang/sglang/sharar_port/logs/inkling_moe_dump_%j.out
S=/ddn/scratch/cornell/cchang
WT=$S/sglang-inkling-moe
LOGS=$HOME/sglang/sharar_port/logs
DUMPS=$S/sharar_port/moe_dump
DRAFT=$S/hf_home/hub/models--incoai--Inkling-2-Mini-DFlash2/snapshots/4f9088ea66c21f2b99ed657d1941c306b03e84d2
echo "[$(date -Is)] $(hostname) $(git -C $WT branch --show-current)@$(git -C $WT rev-parse --short HEAD)"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

measure() {  # measure <gpu> <drafter> <batch>
  local g=$1 drafter=$2 b=$3 port=$((30900 + $1)) spec extra pid log dir=$DUMPS/${2}_b$3
  case $drafter in
    dspark) spec=DSPARK; extra="" ;;
    dflash2) spec=DFLASH; extra="--speculative-draft-model-path $DRAFT --speculative-num-draft-tokens 8 --speculative-draft-attention-backend fa4" ;;
  esac
  rm -rf $dir; log=$LOGS/inkling_moe_dump_server_${drafter}_b${b}_${SLURM_JOB_ID}.log
  (unset RELAX; export WT SPEC=$spec MOE=4:64:128 MAXRUN=$b SGLANG_SHARAR_MOE_DUMP=$dir SGLANG_SHARAR_MOE_DUMP_EVERY=${EVERY:-20}
   exec setsid $WT/sharar_port/scripts/inkling_serve.sh $g $port $extra --disable-decode-cuda-graph --disable-prefill-cuda-graph) > $log 2>&1 &
  pid=$!
  until [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$port/health)" = 200 ]; do
    kill -0 $pid 2>/dev/null || { echo "[$drafter b$b] server died: $(grep -v server_args $log | grep -m1 -E 'Error|error:' | cut -c1-200)"; return 1; }
    sleep 15; done
  echo "[$(date -Is)] $drafter b$b ready"
  (cd $S/sharar-eval && SHARAR_RESULTS=$S/sharar_results VIRTUAL_ENV= timeout $(( ${MINUTES:-15} * 60 )) ~/.local/bin/uv run --frozen \
    sharar-eval run --url http://127.0.0.1:$port --plain --model inkling-2-mini --label ik-moedump-$drafter-b$b --tasks gpqa \
    --limit $((b * 3)) --thinking --reasoning-effort xhigh --temperature 1.0 --top-p 1 --top-k 0 --seed 0 --max-tokens 122880 \
    --concurrency $b --out $S/sharar_port/runs_inkling/_dev/ik-moedump-$drafter-b$b-$SLURM_JOB_ID) > $LOGS/eval_ik-moedump-$drafter-b${b}_$SLURM_JOB_ID.log 2>&1
  kill -TERM -- -$pid 2>/dev/null; wait $pid 2>/dev/null
  echo "[$(date -Is)] $drafter b$b: $(ls $dir 2>/dev/null | wc -l) dump files, $(du -sh $dir 2>/dev/null | cut -f1); accept len $(grep -oE 'accept len: [0-9.]+' $log | awk '{s+=$3; n++} END {if (n) printf "%.2f (n=%d)", s/n, n}')"
}
g=0; for m in ${MEASURE:-dspark:4 dspark:16 dflash2:4 dflash2:16}; do measure $g ${m%%:*} ${m##*:} & g=$((g + 1)); done  # up to 4
wait
echo "[$(date -Is)] done"
