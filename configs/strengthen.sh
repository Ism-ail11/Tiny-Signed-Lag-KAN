#!/usr/bin/env bash
set -euo pipefail

cache="${1:-data/prepared}"
results="${2:-results}"
threads="${3:-2}"

for corpus in lsa64 libras_ufop; do
  for backbone in temporal transformer graph; do
    python -m experiments.adapt_pose "$corpus" --backbone "$backbone" \
      --cache "$cache" --results "$results" --threads "$threads"
  done
done
python -m experiments.calibrate_pose lsa64 --cache "$cache" --results "$results" --graph-extension --threads "$threads"
python -m experiments.calibrate_pose libras_ufop --cache "$cache" --results "$results" --threads "$threads"
for family in compact graph; do
  python -m experiments.joint_refine lsa64 --family "$family" --cache "$cache" --results "$results" --threads "$threads"
done
python -m experiments.select_deployment lsa64 libras_ufop --cache "$cache" --results "$results"
python -m experiments.order_probe --output "$results/synthetic_order_probe.json"
for corpus in lsa64 libras_ufop; do
  python -m experiments.diagnostics "$corpus" --cache "$cache" --results "$results" --threads 1
done
python -m experiments.verify_deployment --cache "$cache" --results "$results"
python -m experiments.verify_baselines --cache "$cache" --results "$results"
python -m reporting.build --cache "$cache" --results "$results"
