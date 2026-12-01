#!/usr/bin/env bash
# Build every (dataset, arch, seed) on the Mac.
set -u
cd "$(dirname "$0")"
for ds in cicids2017 unsw_nb15 ton_iot; do
  for arch in mlp cnn; do
    for seed in 0 1 2; do
      ../../venv/bin/python build.py "$ds" "$arch" "$seed" 2>&1 | grep -v -i warn | tail -1
    done
  done
done
