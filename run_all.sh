#!/usr/bin/env bash
# WearRecover pipeline. Usage: bash run_all.sh [--resume|--force] [--skip=a,b]
set -euo pipefail
cd "$(dirname "$0")"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate wearrecover
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}
MODE=resume; SKIP=""
for a in "$@"; do case $a in --force) MODE=force;; --resume) MODE=resume;; --skip=*) SKIP=${a#--skip=};; esac; done
mkdir -p logs
run() {  # name, output-that-marks-done, command...
  local name=$1 done=$2; shift 2
  [[ ",$SKIP," == *",$name,"* ]] && { echo "skip $name"; return; }
  if [[ $MODE == resume && -e $done ]]; then echo "done $name"; return; fi
  echo "run  $name"; "$@" 2>&1 | tee "logs/$name.log"
}
P=data/processed
run 00_download data/raw/SHA256_local.txt bash scripts/stages/00_download.sh
run 01_build_arrays $P/arrays_2011_2014.npz python scripts/stages/01_build_arrays.py
run 02_cascade_rules results/02_cascade_rules/PROVENANCE.json python scripts/stages/02_cascade_rules.py
run 03_reference results/03_reference/PROVENANCE.json python scripts/stages/03_reference.py
run 04_masks results/04_masks/PROVENANCE.json python scripts/stages/04_masks.py
run 04c_masks_consumer results/04c_masks_consumer/PROVENANCE.json python scripts/stages/04c_masks_consumer.py
run 04b_mask_examples results/04b_mask_examples/PROVENANCE.json python scripts/stages/04b_mask_examples.py
run 05_structure_baselines results/05_structure_baselines/PROVENANCE.json python scripts/stages/05_structure_baselines.py
run 06_h1_summary results/06_h1_summary/PROVENANCE.json python scripts/stages/06_h1_summary.py
for d in 7 8; do
  run 07_train_dev$d results/07_train/dev$d/PROVENANCE.json python scripts/stages/07_train.py --dev $d
  run 08_predict_dev$d results/08_predict/dev$d/PROVENANCE.json python scripts/stages/08_predict.py --dev $d
  run 09_reliability_dev$d results/09_reliability/dev$d/PROVENANCE.json python scripts/stages/09_reliability.py --dev $d
done
run 08_predict_dev7_M7 results/08_predict/dev7_c7_cal_M7_c8_test_M7/PROVENANCE.json python scripts/stages/08_predict.py --dev 7 --only c7_cal_M7,c8_test_M7
run 09_reliability_dev7_M7 results/09_reliability/dev7_M7/PROVENANCE.json python scripts/stages/09_reliability.py --dev 7 --mask M7
run 07_train_dev7_vsrev results/07_train/dev7_vsrev/PROVENANCE.json python scripts/stages/07_train.py --dev 7 --steps vsrev
run 10_real_population results/10_real_population/PROVENANCE.json python scripts/stages/10_real_population.py
for s in empirical income activity consumer unseen; do
  run 11_semisynthetic_$s results/11_semisynthetic/$s/PROVENANCE.json python scripts/stages/11_semisynthetic.py --scenario $s
done
run 12_external_build results/12_external_build/PROVENANCE.json python scripts/stages/12_external_build.py
run 13_external_eval results/13_external_eval/PROVENANCE.json python scripts/stages/13_external_eval.py
run 14_sensitivity results/14_sensitivity/PROVENANCE.json python scripts/stages/14_sensitivity.py
run 15_tables results/15_tables/PROVENANCE.json python scripts/stages/15_tables.py
for f in scripts/figures/Fig[0-9]*.py scripts/figures/FigS*.py; do [[ -e $f ]] && python "$f"; done
echo "pipeline complete"
