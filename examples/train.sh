#!/usr/bin/env bash
# Run once per node. Share the same work directory, inputs and model files.
set -euo pipefail
umask 077
: "${NPROC_PER_NODE:=2}"
: "${NNODES:=1}"
: "${NODE_RANK:=0}"
: "${STRATEGY:=fsdp}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
launcher=(--nproc-per-node "$NPROC_PER_NODE")
if [[ "$NNODES" == 1 ]]; then
    launcher+=(--standalone)
else
    : "${MASTER_ADDR:?Set MASTER_ADDR to the address of the first node}"
    : "${MASTER_PORT:?Set MASTER_PORT to an available port on the first node}"
    launcher+=(--nnodes "$NNODES" --node-rank "$NODE_RANK"
               --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT")
fi
if [[ $# == 0 ]]; then
    echo 'Usage: bash examples/train.sh all --model Qwen3.5-35B-A3B --base PATH --data questions.jsonl --work-dir runs/example [options]' >&2
    exit 2
fi
exec torchrun "${launcher[@]}" --module nmoe.training --strategy "$STRATEGY" "$@"
