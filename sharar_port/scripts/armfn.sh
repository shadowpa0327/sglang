#!/usr/bin/env bash
# armfn.sh <arm: exact|fast|w3|share|relax> <gpus a,b> <port>: one Flash-Next eval arm (TP2, DFlash2 block 8).
arm=$1; gpus=$2; port=$3
# <arm>pg<N> (e.g. fastqadu0.5pg8): the arm with N far pages a DFlash2 draft reads (dflash_far_pages.py, sharar #336),
# which needs the compact draft cache at the draft's 2048-token window
full=$arm; FAR=()
if [[ $arm =~ ^(.+)pg([0-9]+)$ ]]; then
  arm=${BASH_REMATCH[1]}; export SGLANG_DFLASH_DRAFT_PAGES=${BASH_REMATCH[2]}; FAR=(--speculative-draft-window-size 2048)
else
  unset SGLANG_DFLASH_DRAFT_PAGES
fi
PORT_ROOT=${PORT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
W3=${HF_HUB:-/data/ccchang/hf_home/hub}/models--yemara--Qwen3.8-Flash-Next-NVFP4-sharar-w3/snapshots/694e2790772b36297b52bb1dffdc33281d766671
W3QAD=${HF_HUB:-/data/ccchang/hf_home/hub}/models--yemara--Qwen3.8-Flash-Next-NVFP4-sharar-w3-qad/snapshots/5c4c62a62853caebea8cedda7fbed952efa1effe
W3THINK=${HF_HUB:-/data/ccchang/hf_home/hub}/models--shadowpa0327--Qwen3.8-Flash-Next-NVFP4-sharar-w3-think/snapshots/508e2110ded141759d0d5bbcdd81a55ae8aa6080
export SGLANG_SHARAR_W3_REVISION=7b719225242aacd3dbd3f9407468c2ee9a9d2594
# sharar fast on Flash-Next + DFlash2: 3-bit trunk and routed experts, budgeted experts keep 4 / 12 a request / 64 a call,
# relaxed top-2 within 1.0 logits (settings.py profile_defaults, proposer dflash2)
case $arm in
  exact) ;;
  fast)  export SGLANG_SHARAR_W3=$W3 SGLANG_SHARAR_W3_EXPERTS=1 SGLANG_SHARAR_MOE=4:12:64 SGLANG_DFLASH_RELAXED_TOP_K=2 SGLANG_DFLASH_RELAXED_MARGIN=1.0 ;;
  w3)    export SGLANG_SHARAR_W3=$W3 SGLANG_SHARAR_W3_EXPERTS=1 ;;
  share) export SGLANG_SHARAR_MOE=4:12:64 ;;
  relaxshare) export SGLANG_SHARAR_MOE=4:12:64 SGLANG_DFLASH_RELAXED_TOP_K=2 SGLANG_DFLASH_RELAXED_MARGIN=1.0 ;;  # fast without the 3-bit weights
  w3recal)  export SGLANG_SHARAR_W3=$PORT_ROOT/recal/w3_think SGLANG_SHARAR_W3_EXPERTS=1 ;;  # re-fit on thinking traces
  w3qad)    export SGLANG_SHARAR_W3=$W3QAD SGLANG_SHARAR_W3_EXPERTS=1 ;;  # QAD-trained trunk copies, the same routed experts
  w3think)  export SGLANG_SHARAR_W3=$W3THINK SGLANG_SHARAR_W3_EXPERTS=1 ;;  # GPTQ trunk + experts recalibrated on thinking traces
  fastqad)   export SGLANG_SHARAR_W3=$W3QAD SGLANG_SHARAR_W3_EXPERTS=1 SGLANG_SHARAR_MOE=4:12:64 SGLANG_DFLASH_RELAXED_TOP_K=2 SGLANG_DFLASH_RELAXED_MARGIN=1.0 ;;  # fast with the QAD copies
  fastqadg*) export SGLANG_SHARAR_W3=$W3QAD SGLANG_SHARAR_W3_EXPERTS=1 SGLANG_SHARAR_MOE=4:12:64 SGLANG_DFLASH_RELAXED_TOP_K=2 SGLANG_DFLASH_RELAXED_MARGIN=${arm#fastqadg} ;;  # fastqad at greedy margin M: fastqadg0.5 = 2:0.5
  fastthink) export SGLANG_SHARAR_W3=$W3THINK SGLANG_SHARAR_W3_EXPERTS=1 SGLANG_SHARAR_MOE=4:12:64 SGLANG_DFLASH_RELAXED_TOP_K=2 SGLANG_DFLASH_RELAXED_MARGIN=1.0 ;;  # fast with the think copies
  # the fast arms with the MTP drafter: 3-bit copies + expert sharing, exact verification unless a K:M rule is set (eagle_utils relaxed patch)
  fastmtp)      export SPEC=mtp SGLANG_SHARAR_W3=$W3 SGLANG_SHARAR_W3_EXPERTS=1 SGLANG_SHARAR_MOE=4:12:64 ;;
  fastqadmtp)   export SPEC=mtp SGLANG_SHARAR_W3=$W3QAD SGLANG_SHARAR_W3_EXPERTS=1 SGLANG_SHARAR_MOE=4:12:64 ;;
  fastthinkmtp) export SPEC=mtp SGLANG_SHARAR_W3=$W3THINK SGLANG_SHARAR_W3_EXPERTS=1 SGLANG_SHARAR_MOE=4:12:64 ;;
  fastqadmtp21) export SPEC=mtp SGLANG_SHARAR_W3=$W3QAD SGLANG_SHARAR_W3_EXPERTS=1 SGLANG_SHARAR_MOE=4:12:64 SGLANG_DFLASH_RELAXED_TOP_K=2 SGLANG_DFLASH_RELAXED_MARGIN=1.0 ;;  # + relaxed 2:1 on the MTP chain
  fastqadmtpsoft*) export SPEC=mtp SGLANG_SHARAR_W3=$W3QAD SGLANG_SHARAR_W3_EXPERTS=1 SGLANG_SHARAR_MOE=4:12:64 SGLANG_DFLASH_RELAXED_TOP_K=2 SGLANG_DFLASH_RELAXED_MARGIN=1.0 SGLANG_DFLASH_RELAXED_SOFT=${arm#fastqadmtpsoft} ;;  # fastqadmtp21 with the soft roll
  fastqadmtp32) export SPEC=mtp SGLANG_SHARAR_W3=$W3QAD SGLANG_SHARAR_W3_EXPERTS=1 SGLANG_SHARAR_MOE=4:12:64 SGLANG_DFLASH_RELAXED_TOP_K=3 SGLANG_DFLASH_RELAXED_MARGIN=2.0 ;;  # + relaxed 3:2 on the MTP chain
  # gated vs ungated soft rule (2026-11-27): ungated = Hibana's sampled rule, every draft's coin scaled by e^-s (top-k
  # 1000000, margin inf); gated 3:2.0 = Hibana's greedy K:M as the gate; fastqadmtpexact = fastqadmtp under its own name,
  # the same-build MTP exact reference (fastqadmtp's GPQA runs came from another build)
  fastqadmtpexact) export SPEC=mtp SGLANG_SHARAR_W3=$W3QAD SGLANG_SHARAR_W3_EXPERTS=1 SGLANG_SHARAR_MOE=4:12:64 ;;
  fastqadmtpu*) export SPEC=mtp SGLANG_SHARAR_W3=$W3QAD SGLANG_SHARAR_W3_EXPERTS=1 SGLANG_SHARAR_MOE=4:12:64 SGLANG_DFLASH_RELAXED_TOP_K=1000000 SGLANG_DFLASH_RELAXED_MARGIN=inf SGLANG_DFLASH_RELAXED_SOFT=${arm#fastqadmtpu} ;;
  fastqadmtp32soft*) export SPEC=mtp SGLANG_SHARAR_W3=$W3QAD SGLANG_SHARAR_W3_EXPERTS=1 SGLANG_SHARAR_MOE=4:12:64 SGLANG_DFLASH_RELAXED_TOP_K=3 SGLANG_DFLASH_RELAXED_MARGIN=2.0 SGLANG_DFLASH_RELAXED_SOFT=${arm#fastqadmtp32soft} ;;
  w3qadmtp)     export SPEC=mtp SGLANG_SHARAR_W3=$W3QAD SGLANG_SHARAR_W3_EXPERTS=1 ;;  # w3qad with the MTP drafter (no sharing)
  w3trunk)   export SGLANG_SHARAR_W3=$W3 ;;                                                  # 3-bit trunk, NVFP4 experts
  w3experts) export SGLANG_SHARAR_W3=$W3 SGLANG_SHARAR_W3_EXPERTS=1 SGLANG_SHARAR_W3_TRUNK=0 ;;  # 3-bit experts, BF16 trunk
  relax) export SGLANG_DFLASH_RELAXED_TOP_K=2 SGLANG_DFLASH_RELAXED_MARGIN=1.0 ;;
  fastqadexact) export SGLANG_SHARAR_W3=$W3QAD SGLANG_SHARAR_W3_EXPERTS=1 SGLANG_SHARAR_MOE=4:12:64 ;;  # fastqad with exact acceptance
  fastqadsoftnoshare*) export SGLANG_SHARAR_W3=$W3QAD SGLANG_SHARAR_W3_EXPERTS=1 SGLANG_DFLASH_RELAXED_TOP_K=2 SGLANG_DFLASH_RELAXED_MARGIN=1.0 SGLANG_DFLASH_RELAXED_SOFT=${arm#fastqadsoftnoshare}  # fastqadsoft<s> without expert sharing
                export SGLANG_DFLASH_RELAXED_STATS=$PORT_ROOT/logs/relaxed_stats_${arm}_${SLURM_JOB_ID:-local}.json ;;
  fastqadsoft*) export SGLANG_SHARAR_W3=$W3QAD SGLANG_SHARAR_W3_EXPERTS=1 SGLANG_SHARAR_MOE=4:12:64 SGLANG_DFLASH_RELAXED_TOP_K=2 SGLANG_DFLASH_RELAXED_MARGIN=1.0 SGLANG_DFLASH_RELAXED_SOFT=${arm#fastqadsoft}  # fastqad with the soft roll (fastqadsoft0.5: s = 0.5)
                export SGLANG_DFLASH_RELAXED_STATS=$PORT_ROOT/logs/relaxed_stats_${arm}_${SLURM_JOB_ID:-local}.json ;;
  fastqadu*) export SGLANG_SHARAR_W3=$W3QAD SGLANG_SHARAR_W3_EXPERTS=1 SGLANG_SHARAR_MOE=4:12:64 SGLANG_DFLASH_RELAXED_TOP_K=1000000 SGLANG_DFLASH_RELAXED_MARGIN=inf SGLANG_DFLASH_RELAXED_SOFT=${arm#fastqadu}  # DFlash2, ungated soft rule
                export SGLANG_DFLASH_RELAXED_STATS=$PORT_ROOT/logs/relaxed_stats_${arm}_${SLURM_JOB_ID:-local}.json ;;
  fastqad32soft*) export SGLANG_SHARAR_W3=$W3QAD SGLANG_SHARAR_W3_EXPERTS=1 SGLANG_SHARAR_MOE=4:12:64 SGLANG_DFLASH_RELAXED_TOP_K=3 SGLANG_DFLASH_RELAXED_MARGIN=2.0 SGLANG_DFLASH_RELAXED_SOFT=${arm#fastqad32soft}  # DFlash2, gated 3:2.0
                export SGLANG_DFLASH_RELAXED_STATS=$PORT_ROOT/logs/relaxed_stats_${arm}_${SLURM_JOB_ID:-local}.json ;;
  *) echo "unknown arm $arm"; exit 2 ;;
esac
CTX=${CTX:-40960} MAXRUN=${MAXRUN:-16} exec $PORT_ROOT/scripts/serve.sh flashnext $gpus $port fn-$full \
  --served-model-name qwen38-flashnext --disable-shared-experts-fusion "${FAR[@]}"
