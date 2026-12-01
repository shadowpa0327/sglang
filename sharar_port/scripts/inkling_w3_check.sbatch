#!/usr/bin/env bash
# Gate for the Inkling-2-Mini W3 accuracy runs (submit them with --dependency=afterok on this job): two DSpark exact
# servers from this worktree, GPU 0 on Hibana's W3 checkpoint (W3=$W3DIR, every attach check on: SGLANG_SHARAR_W3_CHECK=1),
# GPU 1 the release checkpoint, then on both: GSM8K first 250 greedy with thinking off (reasoning effort none,
# sharar-eval-effort) and GSM8K first 100 sampled as the real evals (T 1.0, top-p 1, top-k 0, effort xhigh, 32K cap,
# sharar-eval-ik). Exits non-zero unless the W3 attach checks passed (kernel vs its torch reference, 3-bit vs the NVFP4 /
# MXFP8 experts and the BF16 attention), every 3-bit attention linear served a decode/verify call (coverage 48/48), the
# 3-bit experts served both decode/verify and the other forwards, and W3's GSM8K is within 4 points of the release's
# on both settings.
# RELAX (K:M:s) and MOE (keep:per_request:budget), job-wide: both servers run them (W3 + the stack against the release +
# the stack); then the W3 server must also log expert sharing in decode/verify.
#SBATCH -J ik-w3-check
#SBATCH -p beta_test
#SBATCH --qos=test
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=72
#SBATCH -t 1:30:00
#SBATCH --no-requeue
#SBATCH -o /mnt/home/cchang/sglang/sharar_port/logs/inkling_w3_check_%j.out
S=/ddn/scratch/cornell/cchang
WT=$S/sglang-inkling-w3
W3DIR=${W3DIR:-$S/models/inkling2-mini-hibana-w3-97a6095}
EVAL_G=$S/sharar-eval-effort
EVAL_S=$S/sharar-eval-ik
LOGS=$HOME/sglang/sharar_port/logs
OUT=$S/sharar_port/runs_inkling/w3_check_$SLURM_JOB_ID; mkdir -p $OUT
STACK_RELAX=$RELAX STACK_MOE=$MOE
rev="$(git -C $WT branch --show-current)@$(git -C $WT rev-parse --short HEAD)$(git -C $WT diff --quiet || echo -dirty)"
echo "[$(date -Is)] $(hostname) $rev, relax ${STACK_RELAX:-exact} moe ${STACK_MOE:-none}, W3 $W3DIR, evals $(git -C $EVAL_G rev-parse --short HEAD) / $(git -C $EVAL_S rev-parse --short HEAD)"
SLOG() { echo $LOGS/inkling_w3_check_server_$1_$SLURM_JOB_ID.log; }
serve() {  # serve <gpu> <port> <arm: w3 | base>
  (unset RELAX MOE TRUNK TRUNK_CHECK TWIST W3 W3_PARTS W3_CHECK; export WT SPEC=DSPARK MAXRUN=16 CTX=65536
   [ $3 = w3 ] && export W3=$W3DIR W3_CHECK=1
   [ -n "$STACK_RELAX" ] && export RELAX=$STACK_RELAX; [ -n "$STACK_MOE" ] && export MOE=$STACK_MOE
   exec setsid $WT/sharar_port/scripts/inkling_serve.sh $1 $2) > $(SLOG $3) 2>&1 &
  echo $!
}
p0=$(serve 0 31710 w3); p1=$(serve 1 31711 base)
for port in 31710 31711; do
  until [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$port/health)" = 200 ]; do
    if ! kill -0 $p0 2>/dev/null || ! kill -0 $p1 2>/dev/null; then
      echo "a server died:"; grep -h -m6 -E "Error|error:|Traceback|failed" $(SLOG w3) $(SLOG base) | cut -c1-300
      kill -TERM -- -$p0 -$p1 2>/dev/null; exit 1
    fi
    sleep 15; done; done
echo "[$(date -Is)] both ready"; grep -h -m1 "^inkling_serve:" $(SLOG w3) $(SLOG base) | cut -c1-260
grep -h "sharar W3" $(SLOG w3) | grep -v "^\s*$" | cut -c1-400 | head -12
evals=()
for pair in "31710 w3" "31711 base"; do set -- $pair
  (cd $EVAL_G && SHARAR_RESULTS=$S/sharar_results VIRTUAL_ENV= ~/.local/bin/uv run --frozen sharar-eval run --url http://127.0.0.1:$1 --plain \
     --model inkling-2-mini --label w3check-$2-greedy --tasks gsm8k --limit 250 --temperature 0 --reasoning-effort none --concurrency 16 \
     --engine "sglang $rev gb200 DSPARK tp1 exact w3=$2 greedy check" --out $OUT/$2-greedy
   cd $EVAL_S && SHARAR_RESULTS=$S/sharar_results VIRTUAL_ENV= ~/.local/bin/uv run --frozen sharar-eval run --url http://127.0.0.1:$1 --plain \
     --model inkling-2-mini --label w3check-$2-sampled --tasks gsm8k --limit 100 --thinking --reasoning-effort xhigh \
     --temperature 1.0 --top-p 1 --top-k 0 --seed 0 --max-tokens 32768 --concurrency 16 \
     --engine "sglang $rev gb200 DSPARK tp1 exact w3=$2 sampled check" --out $OUT/$2-sampled) > $LOGS/inkling_w3_check_eval_$2_$SLURM_JOB_ID.log 2>&1 &
  evals+=($!)
done
wait "${evals[@]}"
accept() { grep -oE 'accept len: [0-9.]+' $1 | grep -oE '[0-9.]+$' | awk '{s+=$1; n++} END {printf "%.3f", n ? s/n : 0}'; }
a0=$(accept $(SLOG w3)); a1=$(accept $(SLOG base))
kill -TERM -- -$p0 -$p1 2>/dev/null; wait
STACK_MOE=$STACK_MOE python3 - "$OUT" "$(SLOG w3)" "$a0" "$a1" <<'EOF'
import glob, json, re, sys
out, log, a_w3, a_base = sys.argv[1], open(sys.argv[2], errors="ignore").read(), float(sys.argv[3]), float(sys.argv[4])
res = {}
for arm in ("w3", "base"):
    for mode in ("greedy", "sampled"):
        xs = [x for f in glob.glob(f"{out}/{arm}-{mode}/gsm8k/s*.json") for x in json.load(open(f))["items"]]
        if xs:
            toks = [x.get("completion_tokens") or 0 for x in xs]
            res[(arm, mode)] = (100 * sum(x["correct"] for x in xs) / len(xs), sum(toks) / len(toks), len(xs))
        print(f"{arm:5} {mode:8} " + (f"{res[(arm, mode)][2]} items, accuracy {res[(arm, mode)][0]:.1f}%, mean completion {res[(arm, mode)][1]:.0f} tokens"
                                      if (arm, mode) in res else "NO RESULTS"))
print(f"accept len: w3 {a_w3:.3f}, base {a_base:.3f}")
for line in re.findall(r"sharar W3 check[^\n]*", log):
    print(line[:300])
near = lambda m: (("w3", m) in res and ("base", m) in res and res[("w3", m)][0] >= res[("base", m)][0] - 4.0)
checks = {"attach checks ran (attention and experts)": "sharar W3 check (Inkling attention" in log and "kernel vs torch reference" in log
                                                         and "Inkling experts vs the checkpoint" in log,
          "decode coverage 48/48": "decode coverage 48/48" in log,
          "3-bit qkvr in decode/verify": "3-bit qkvr (q k v gate) in decode/verify" in log,
          "3-bit wo_ud in decode/verify": "3-bit path in decode/verify" in log,
          "3-bit experts in decode/verify": "3-bit routed experts (decode/verify)" in log,
          "3-bit experts in the other forwards (prefill)": "3-bit routed experts (other forwards)" in log,
          "no original-weight fallback in decode": "original weights" not in log,
          "results for both arms and modes": len(res) == 4,
          "W3 greedy GSM8K within 4 points of the release": near("greedy"),
          "W3 sampled GSM8K within 4 points of the release": near("sampled")}
import os
if os.environ.get("STACK_MOE"):
    checks["expert sharing in decode/verify (W3 server)"] = "expert sharing in decode/verify" in log
for k, ok in checks.items():
    print(f"{'PASS' if ok else 'FAIL'}: {k}")
sys.exit(0 if all(checks.values()) else 1)
EOF
rc=$?; echo "[$(date -Is)] done, rc=$rc"; exit $rc
