#!/usr/bin/env bash
# Gate for inkling_greedy_sweep.sbatch (submit the sweep with --dependency=afterok on this job): two DSpark servers from
# this worktree, exact and RELAX=3:2.0, the first 50 GSM8K and MMLU-Pro items at temperature 0 and reasoning effort none
# (sharar-eval-effort). Exits non-zero unless the answers are short (no thinking: GSM8K under 1,000 tokens on average),
# exact GSM8K scores at least 80%, the relaxed server's GSM8K at least 70%, and the relaxed server accepts more per verify
# round than the exact one (the greedy rule is live).
#SBATCH -J ik-greedy-check
#SBATCH -p beta_test
#SBATCH --qos=test
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=72
#SBATCH -t 1:00:00
#SBATCH --no-requeue
#SBATCH -o /mnt/home/cchang/sglang/sharar_port/logs/inkling_greedy_check_%j.out
S=/ddn/scratch/cornell/cchang
WT=$S/sglang-inkling-moe
EVAL=$S/sharar-eval-effort
LOGS=$HOME/sglang/sharar_port/logs
OUT=$S/sharar_port/greedy_check_$SLURM_JOB_ID; mkdir -p $OUT
echo "[$(date -Is)] $(hostname) $(git -C $WT branch --show-current)@$(git -C $WT rev-parse --short HEAD)$(git -C $WT diff --quiet || echo -dirty), eval $(git -C $EVAL branch --show-current)@$(git -C $EVAL rev-parse --short HEAD)"
serve() {  # serve <gpu> <port> <relax or ->
  (unset RELAX MOE TRUNK TRUNK_CHECK; export WT SPEC=DSPARK MAXRUN=16; [ "$3" != - ] && export RELAX=$3
   exec setsid $WT/sharar_port/scripts/inkling_serve.sh $1 $2) > $LOGS/inkling_greedy_check_server_g$1_$SLURM_JOB_ID.log 2>&1 &
  echo $!
}
p0=$(serve 0 31700 -); p1=$(serve 1 31701 3:2.0)
for port in 31700 31701; do
  until [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$port/health)" = 200 ]; do
    if ! kill -0 $p0 2>/dev/null || ! kill -0 $p1 2>/dev/null; then
      echo "a server died:"; grep -h -m4 -E "Error|error:|Traceback" $LOGS/inkling_greedy_check_server_g[01]_$SLURM_JOB_ID.log | cut -c1-220
      kill -TERM -- -$p0 -$p1 2>/dev/null; exit 1
    fi
    sleep 15; done; done
echo "[$(date -Is)] both ready"; grep -h -m1 "^inkling_serve:" $LOGS/inkling_greedy_check_server_g[01]_$SLURM_JOB_ID.log | cut -c1-200
evals=()
for pair in "31700 exact" "31701 k3m2.0"; do set -- $pair
  (cd $EVAL && SHARAR_RESULTS=$S/sharar_results VIRTUAL_ENV= ~/.local/bin/uv run --frozen sharar-eval run --url http://127.0.0.1:$1 --plain \
    --model inkling-2-mini --label greedycheck-$2 --tasks gsm8k,mmlupro --limit 50 --temperature 0 --reasoning-effort none --concurrency 16 \
    --engine "greedy check $2" --out $OUT/$2) > $LOGS/inkling_greedy_check_eval_$2_$SLURM_JOB_ID.log 2>&1 &
  evals+=($!)
done
wait "${evals[@]}"  # the evals only: the servers run until killed
accept() { grep -oE 'accept len: [0-9.]+' $1 | grep -oE '[0-9.]+$' | awk '{s+=$1; n++} END {printf "%.3f", n ? s/n : 0}'; }
a0=$(accept $LOGS/inkling_greedy_check_server_g0_$SLURM_JOB_ID.log); a1=$(accept $LOGS/inkling_greedy_check_server_g1_$SLURM_JOB_ID.log)
kill -TERM -- -$p0 -$p1 2>/dev/null; wait
python3 - "$OUT" "$a0" "$a1" <<'EOF'
import glob, json, os, sys
out, a_exact, a_relax = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
res = {}
for name in ("exact", "k3m2.0"):
    for task in ("gsm8k", "mmlupro"):
        xs = [x for f in glob.glob(f"{out}/{name}/{task}/s*.json") for x in json.load(open(f))["items"]]
        if xs:
            toks = [x.get("completion_tokens") or 0 for x in xs]
            res[(name, task)] = (sum(x["correct"] for x in xs) / len(xs), sum(toks) / len(toks), len(xs), sum(x.get("relaxed_tokens") or 0 for x in xs))
        print(f"{name:7} {task:8} " + (f"{res[(name, task)][2]} items, accuracy {100 * res[(name, task)][0]:.1f}%, mean completion {res[(name, task)][1]:.0f} tokens, relaxed tokens {res[(name, task)][3]}" if (name, task) in res else "NO RESULTS"))
print(f"accept len: exact {a_exact:.3f}, 3:2.0 {a_relax:.3f}")
checks = {"results for both servers and tasks": len(res) == 4,
          "no thinking (exact GSM8K under 1,000 tokens)": ("exact", "gsm8k") in res and 0 < res[("exact", "gsm8k")][1] < 1000,
          "exact GSM8K at least 80%": ("exact", "gsm8k") in res and res[("exact", "gsm8k")][0] >= 0.8,
          "3:2.0 GSM8K at least 70%": ("k3m2.0", "gsm8k") in res and res[("k3m2.0", "gsm8k")][0] >= 0.7,
          "greedy rule live (3:2.0 accepts more per round)": a_relax >= a_exact + 0.1}
for k, ok in checks.items():
    print(f"{'PASS' if ok else 'FAIL'}: {k}")
sys.exit(0 if all(checks.values()) else 1)
EOF
rc=$?; echo "[$(date -Is)] done, rc=$rc"; exit $rc
