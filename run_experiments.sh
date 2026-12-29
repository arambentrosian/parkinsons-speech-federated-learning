#!/usr/bin/env bash
# Two experiments, centralized and federated:
#  1. metadata: E0 (audio only) vs E3 (audio + age + sex), one dataset at a time
#  2. cross-site: Italian + Spanish as two hospitals (E0)
#
# Usage (from the repo root):
#   ./run_experiments.sh central spanish            # centralized E0+E3, both backbones
#   ./run_experiments.sh fl spanish                 # federated   E0+E3, both backbones
#   ./run_experiments.sh all spanish italian        # everything (italian E3 needs its metadata)
#   SEEDS="42 43 44" ./run_experiments.sh all spanish
#   METADATA=false ./run_experiments.sh fl spanish  # E0 only (METADATA=true: E3 only)
#   FL_STRATEGY=fedprox PROXIMAL_MU=0.001 ./run_experiments.sh fl spanish
#   FL_CLIENTS=4 METADATA=false ./run_experiments.sh fl spanish   # 4 clients: same train/val/test
#     speakers as centralized and 2 clients, dealt across 4 clients (task.regrouped_client_splits)
#   (federated outputs go to parkinson/results/experiments/<Strategy>/, e.g. FedProx/;
#    centralized outputs to parkinson_centralized/results/experiments/Centralized/)
#   ./run_experiments.sh xsite                      # cross-site, both backbones (FedAvg)
#   FL_STRATEGY=fedprox PROXIMAL_MU=0.001 ./run_experiments.sh xsite
#   FL_STRATEGY=fedocw XSITE_STEPS=fl ./run_experiments.sh xsite   # federated step only
#   (outputs under */results/experiments/CrossSite/<Strategy>/)
#
# Every run uses the same protocol: speaker-grouped, label-stratified splits
# (test = each federated client's original 20% test speakers, split seed 42;
# centralized runs use the union of the clients' splits, so both environments
# train, select and test on the same speakers), a validation split of
# 12.5% of the TRAIN speakers for early stopping / best-model selection, and
# the pyproject/centralized defaults for epochs/rounds, lr, batch size and
# patience. Federated: 2 clients (superlink connection "local-simulation-2c"
# in ~/.flwr/config.toml), FedAvg. E0 and E3 differ only in --use-metadata.
#
# xsite: each dataset is one hospital (federated client 0 = Italian, client 1 =
# Spanish), each keeping exactly its single-dataset splits. Per backbone/seed,
# E0 (audio only): local only (the centralized single-dataset E0 run in
# Centralized/, trained only if missing), centralized pooled over both hospitals,
# federated cross-site, and the federated model fine-tuned locally at each
# hospital. Selection weighs both hospitals equally (mean of the per-hospital
# validation accuracies); test results are reported per hospital.
set -euo pipefail

REPO="$(cd "$(dirname "$0")" && pwd)"
VAL_SIZE=0.125
SEEDS="${SEEDS:-42}"
METADATA="${METADATA:-false true}"  # false = E0, true = E3
MODELS=("facebook/wav2vec2-xls-r-300m" "openai/whisper-small")
FL_CLIENTS="${FL_CLIENTS:-2}"          # federated clients per dataset (connection local-simulation-<n>c)
FL_CONNECTION="local-simulation-${FL_CLIENTS}c"
FL_STRATEGY="${FL_STRATEGY:-fedavg}"   # any key of STRATEGIES in parkinson/server_app.py
PROXIMAL_MU="${PROXIMAL_MU:-}"         # FedProx mu; empty = pyproject default
XSITE_STEPS="${XSITE_STEPS:-local pooled fl ft}"  # xsite steps to run (local, pooled, fl, ft)

MODE="${1:-}"
shift || true
DATASETS=("$@")

run_central() { # dataset model seed use_metadata(true|false) [extra centralized_train.py args]
  local meta_flag=""
  [[ "$4" == "true" ]] && meta_flag="--use-metadata"
  (cd "$REPO/parkinson_centralized" && .venv/bin/python centralized_train.py \
    --dataset "$1" --model-name "$2" --val-size "$VAL_SIZE" --seed "$3" $meta_flag "${@:5}")
}

run_fl() { # dataset model seed use_metadata(true|false)
  # --stream blocks until the run finishes, so runs never overlap on the GPU.
  (cd "$REPO/parkinson" && .venv/bin/flwr run . "$FL_CONNECTION" --stream --run-config \
    "dataset=\"$1\" model-name=\"$2\" use-metadata=$4 val-size=$VAL_SIZE seed=$3 strategy=\"$FL_STRATEGY\"${PROXIMAL_MU:+ proximal-mu=$PROXIMAL_MU}")
}

strategy_folder() { # strategy key -> results folder name (as STRATEGY_FOLDERS in server_app.py)
  case "$1" in
    fedavg) echo FedAvg ;; fedprox) echo FedProx ;; fedadam) echo FedAdam ;; fedocw) echo FedOcw ;;
    *) echo "$1" ;;
  esac
}

latest_run() { # environment-dir path-under-experiments -> latest output dir of that run (empty if none)
  ls -d "$REPO/$1/results/experiments/$2"/*/ 2>/dev/null | sort | tail -n 1
}

if [[ "$MODE" == "xsite" ]]; then
  if [[ "$FL_CLIENTS" != "2" ]]; then echo "xsite uses 2 clients (one per hospital)" >&2; exit 1; fi
  SITES=("italian" "spanish")
  XS="CrossSite/$(strategy_folder "$FL_STRATEGY")"
  MU_TAG=""
  if [[ "$FL_STRATEGY" == "fedprox" ]]; then  # same formatting as the server's run name
    MU_TAG="_mu$(python3 -c "print(f'{float(\"${PROXIMAL_MU:-0.01}\"):g}')")"
  fi
  for model in "${MODELS[@]}"; do
    tag="${model##*/}"
    for seed in $SEEDS; do
      has_step() { [[ " $XSITE_STEPS " == *" $1 "* ]]; }
      for site in "${SITES[@]}"; do  # local only
        has_step local || continue
        if [[ -n "$(latest_run parkinson_centralized "Centralized/${site}_${tag}_E0_central_seed${seed}")" ]]; then
          echo "local-only ${site} ${tag} seed ${seed}: existing run in Centralized/ reused"
        else
          run_central "$site" "$model" "$seed" false
        fi
      done
      if has_step pooled; then run_central "italian,spanish" "$model" "$seed" false --results-folder "$XS"; fi
      if has_step fl; then run_fl "italian,spanish" "$model" "$seed" false; fi  # federated cross-site
      has_step ft || continue
      fl_dir="$(latest_run parkinson "$XS/italian+spanish_${tag}_E0_xsite_fl2c_${FL_STRATEGY}${MU_TAG}_seed${seed}")"
      if [[ -z "$fl_dir" ]]; then
        echo "federated cross-site run for ${tag} seed ${seed} not found under $XS" >&2
        exit 1
      fi
      for site in "${SITES[@]}"; do  # federated + local fine-tuning
        run_central "$site" "$model" "$seed" false --results-folder "$XS" --init-from "${fl_dir}best_model.pt"
      done
    done
  done
  exit 0
fi

if [[ ! "$MODE" =~ ^(central|fl|all)$ || ${#DATASETS[@]} -eq 0 ]]; then
  sed -n '2,20p' "$0"
  exit 1
fi

for dataset in "${DATASETS[@]}"; do
  for model in "${MODELS[@]}"; do
    for seed in $SEEDS; do
      for meta in $METADATA; do
        if [[ "$MODE" == "central" || "$MODE" == "all" ]]; then
          run_central "$dataset" "$model" "$seed" "$meta"
        fi
        if [[ "$MODE" == "fl" || "$MODE" == "all" ]]; then
          run_fl "$dataset" "$model" "$seed" "$meta"
        fi
      done
    done
  done
done
