#!/usr/bin/env bash
# Smoke test of the far-page port (sharar PR #336): Qwen3.8-27B + its DFlash2 draft, exact verification, two TP1 servers
# side by side with the compact draft cache (--speculative-draft-window-size 2048): far pages off (GPU 0) and
# SGLANG_DFLASH_DRAFT_PAGES=8 (GPU 1). RULER v2 at 32K, the first 24 items (every task twice), greedy, thinking off,
# one request at a time. Exits non-zero unless the far-page math tests pass, both servers answer every item with no
# traceback, far pages fire, and pages raise the accepted length; reports how many answers came out identical (exact
# verification is lossless, but a different acceptance pattern changes the target's batch shapes, so a near tie can
# flip) and both scores.
#SBATCH -J far-pages-check
#SBATCH -p beta_test
#SBATCH --qos=test
#SBATCH -N 1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=72
#SBATCH -t 2:00:00
#SBATCH --no-requeue
#SBATCH -o /ddn/scratch/cornell/cchang/sglang-far-pages/sharar_port/logs/far_pages_check_%j.out
PORT_ROOT=/ddn/scratch/cornell/cchang/sglang-far-pages/sharar_port
export ENV_SH=$PORT_ROOT/scripts/env_gb200.sh PORT_ROOT
source $ENV_SH
EVAL=${EVAL:-/ddn/scratch/cornell/cchang/sharar-eval-fn}
export SHARAR_RESULTS=/ddn/scratch/cornell/cchang/sharar_results
export CTX=73728 MAXRUN=4
LIMIT=${LIMIT:-24}; TASK=${TASK:-ruler2-32k}
COMMIT=$(git -C $PORT_ROOT rev-parse --short HEAD)$(git -C $PORT_ROOT diff --quiet || echo -dirty)
OUT=$PORT_ROOT/far_pages_check_$SLURM_JOB_ID; mkdir -p $OUT $PORT_ROOT/logs
echo "[$(date -Is)] $(hostname) $(git -C $PORT_ROOT branch --show-current)@$COMMIT task $TASK limit $LIMIT"
rc=0
(cd /tmp && PYTHONPATH=$(dirname $PORT_ROOT) python $PORT_ROOT/scripts/test_far_pages.py) 2>&1 | grep -v -i warn | tail -6
[ ${PIPESTATUS[0]} -eq 0 ] || rc=1
serve() {  # serve <gpu> <port> <pages> <log>
  (unset SGLANG_DFLASH_DRAFT_PAGES; [ $3 -gt 0 ] && export SGLANG_DFLASH_DRAFT_PAGES=$3
   exec setsid $PORT_ROOT/scripts/serve.sh 27b $1 $2 far$3 --speculative-draft-window-size 2048 --served-model-name qwen38-27b) > $4 2>&1 &
  echo $!
}
l0=$PORT_ROOT/logs/far_check_server_off_$SLURM_JOB_ID.log; l8=$PORT_ROOT/logs/far_check_server_p8_$SLURM_JOB_ID.log
p0=$(serve 0 31700 0 $l0); p8=$(serve 1 31701 8 $l8)
for port in 31700 31701; do
  until [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$port/health)" = 200 ]; do
    if ! kill -0 $p0 2>/dev/null || ! kill -0 $p8 2>/dev/null; then
      echo "a server died: $(grep -h -m3 -E 'Error|Traceback' $l0 $l8 | cut -c1-240)"; kill -TERM -- -$p0 -$p8 2>/dev/null; exit 1; fi
    sleep 15; done; done
echo "[$(date -Is)] both ready; $(grep -h -m1 'DFLASH far pages:' $l8 | cut -c1-200)"
evals=()
for pair in "31700 off" "31701 p8"; do set -- $pair
  (cd $EVAL && VIRTUAL_ENV= ~/.local/bin/uv run --frozen sharar-eval run --url http://127.0.0.1:$1 --plain --model qwen38-27b \
    --label far-check-$2 --tasks $TASK --limit $LIMIT --concurrency 1 --engine "sglang draft-far-pages@$COMMIT gb200 27b $2" \
    --out $OUT/$2) > $PORT_ROOT/logs/far_check_eval_$2_$SLURM_JOB_ID.log 2>&1 &
  evals+=($!)
done
wait "${evals[@]}"
accept() { grep -oE 'accept len: [0-9.]+' $1 | grep -oE '[0-9.]+$' | awk '{s+=$1; n++} END {printf "%.3f", n ? s/n : 0}'; }
a0=$(accept $l0); a8=$(accept $l8)
kill -TERM -- -$p0 -$p8 2>/dev/null; wait $p0 $p8 2>/dev/null
packed=$(grep -h 'DFLASH far pages: packed' $l8 | tail -1 | cut -c1-200)
errs=$(cat $l0 $l8 | grep -c Traceback)
python3 - "$OUT" "$a0" "$a8" "$errs" "$LIMIT" "$packed" <<'EOF'
import glob, json, sys
out, a0, a8, errs, limit, packed = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
def load(arm):
    return {x["id"]: x for f in glob.glob(f"{out}/{arm}/*/s*.json") for x in json.load(open(f))["items"]}
off, on = load("off"), load("p8")
same = sum(1 for k in off if k in on and off[k]["text_tail"] == on[k]["text_tail"] and off[k]["completion_tokens"] == on[k]["completion_tokens"])
s0 = sum(x["score"] for x in off.values()) / max(len(off), 1); s8 = sum(x["score"] for x in on.values()) / max(len(on), 1)
print(f"items off {len(off)} / on {len(on)}; identical answers {same} of {min(len(off), len(on))}; score off {s0:.1f}, pages {s8:.1f}")
print(f"accepted per round: off {a0:.3f}, pages {a8:.3f} ({100 * (a8 / a0 - 1) if a0 else 0:+.0f}%); server tracebacks {errs}")
print(f"far pages activity: {packed or 'none logged'}")
ok = len(off) == len(on) == limit and errs == 0 and "packed" in packed and a8 > a0
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
EOF
[ $? -eq 0 ] || rc=1
echo "[$(date -Is)] done, rc=$rc"; exit $rc
