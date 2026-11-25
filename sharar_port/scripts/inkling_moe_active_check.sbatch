#!/usr/bin/env bash
# Is expert sharing live in the replayed CUDA graphs? Greedy outputs of the same prompts, one request at a time, on two
# DSpark servers from this worktree: no sharing (GPU 0) and MOE=2:6:24 (GPU 1; alone, a request's cap is 6 experts a
# call). Live sharing must change some outputs; identical outputs everywhere would mean the graphs replay unshared.
#SBATCH -J ik-moe-check
#SBATCH -p beta_test
#SBATCH --qos=test
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=72
#SBATCH -t 1:00:00
#SBATCH --no-requeue
#SBATCH -o /mnt/home/cchang/sglang/sharar_port/logs/inkling_moe_check_%j.out
S=/ddn/scratch/cornell/cchang
WT=$S/sglang-inkling-moe
LOGS=$HOME/sglang/sharar_port/logs
OUT=$S/sharar_port/moe_check_$SLURM_JOB_ID; mkdir -p $OUT
echo "[$(date -Is)] $(hostname) $(git -C $WT branch --show-current)@$(git -C $WT rev-parse --short HEAD)"
serve() {  # serve <gpu> <port> <moe or ->
  (unset RELAX MOE; export WT SPEC=DSPARK MAXRUN=4; [ "$3" != - ] && export MOE=$3
   exec setsid $WT/sharar_port/scripts/inkling_serve.sh $1 $2) > $LOGS/inkling_moe_check_server_g$1_$SLURM_JOB_ID.log 2>&1 &
  echo $!
}
p0=$(serve 0 31100 -); p1=$(serve 1 31101 2:6:24)
for port in 31100 31101; do
  until [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$port/health)" = 200 ]; do sleep 15; done; done
echo "[$(date -Is)] both ready"
grep -h -m1 "^inkling_serve:" $LOGS/inkling_moe_check_server_g[01]_$SLURM_JOB_ID.log | cut -c1-200
$S/envs/sglang-main/bin/python -I - "$OUT" <<'EOF'
import json, sys, urllib.request
out = sys.argv[1]
prompts = ["What is the derivative of x^3 * sin(x)? Show the steps.",
           "Explain why the sky is blue in three sentences.",
           "A train travels 120 km in 1.5 hours, then 80 km in 1 hour. What is its average speed?",
           "Name the four fundamental forces and one property of each.",
           "Write a Python function that returns the n-th Fibonacci number iteratively.",
           "What is the pKa of acetic acid, roughly, and what does it mean?",
           "Summarize the causes of the French Revolution briefly.",
           "If a fair die is rolled twice, what is the probability the sum is 8?"]
res = {}
for port in (31100, 31101):
    res[port] = []
    for q in prompts:
        body = {"model": "x", "messages": [{"role": "user", "content": q}], "max_tokens": 768, "temperature": 0,
                "chat_template_kwargs": {"reasoning_effort": "none"}}
        c = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                       json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600))
        m = c["choices"][0]["message"]
        res[port].append((m.get("reasoning_content") or "") + "\n----\n" + (m.get("content") or ""))
json.dump(res, open(f"{out}/outputs.json", "w"), indent=1)
same = 0
for i, (a, b) in enumerate(zip(res[31100], res[31101])):
    k = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
    same += a == b
    print(f"prompt {i}: {'IDENTICAL' if a == b else f'differs from char {k} (lengths {len(a)} / {len(b)})'}")
print(f"identical outputs: {same}/{len(prompts)} -> sharing {'NOT visible (check!)' if same == len(prompts) else 'live in the replayed graphs'}")
EOF
kill -TERM -- -$p0 -$p1 2>/dev/null; wait
echo "[$(date -Is)] done"
