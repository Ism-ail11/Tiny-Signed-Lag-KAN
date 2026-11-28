#!/usr/bin/env bash
set -euo pipefail

cache="${1:-data/prepared}"
results="${2:-results}"

python -m experiments.run lsa64 --cache "$cache" --results "$results" --suite primary
python -m experiments.run lsa64 --cache "$cache" --results "$results" --suite ablations --epochs 34
python -m experiments.repeats lsa64 --cache "$cache" --results "$results" --epochs 34
python -m experiments.baselines lsa64 --cache "$cache" --results "$results" --threads 1
python -m experiments.optimize lsa64 --cache "$cache" --results "$results" --threads 2
python -m experiments.optimize lsa64 --cache "$cache" --results "$results" --threads 1 --pose-initialization temporal
python -m experiments.optimize lsa64 --cache "$cache" --results "$results" --threads 1 --pose-initialization temporal-cnn --qat-epochs 5

python -m experiments.run libras_ufop --cache "$cache" --results "$results" --suite primary --threads 2
python -m experiments.baselines libras_ufop --cache "$cache" --results "$results" --threads 2
python -m experiments.optimize libras_ufop --cache "$cache" --results "$results" --threads 2
python -m experiments.optimize libras_ufop --cache "$cache" --results "$results" --threads 2 --pose-initialization temporal-cnn --qat-epochs 5
python -m experiments.optimize libras_ufop --cache "$cache" --results "$results" --threads 2 --pose-initialization transformer --qat-epochs 5

for corpus in lsa64 libras_ufop; do
  python -m experiments.refine "$corpus" --cache "$cache" --results "$results" --variant attention
  python -m experiments.refine "$corpus" --cache "$cache" --results "$results" --variant viewpoint
  python -m experiments.combine_pose "$corpus" --cache "$cache" --results "$results"
  python -m experiments.refine "$corpus" --cache "$cache" --results "$results" --variant distill
done

bash configs/strengthen.sh "$cache" "$results"
