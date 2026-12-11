#!/usr/bin/env bash
# Run all 18 simulations needed for Figs. 2 and 3 (config.all_runs()).
#
#   ./run_all.sh <outdir> [extra run_m51.py options]
#   e.g. ./run_all.sh /scratch/m51 --tmax 500   (recommended: identical output, less CPU)
#
# On a cluster, submit one job per index instead, e.g. with SLURM:
#   sbatch --array=0-17 --cpus-per-task=16 --wrap \
#     "cd $(pwd) && OMP_NUM_THREADS=16 python run_m51.py --index \$SLURM_ARRAY_TASK_ID --outdir <outdir>"
#
# Run indices (see config.all_runs):
#   0-5   Fig. 2, D0 = 2e28   : A adv, A noadv, B adv, B noadv, C adv, C noadv
#   6-11  Fig. 2, D0 = 6.6e28 : same order
#   12-17 Fig. 3              : A/B/C at D0 = 2e28 (f = 0.4, 0.2, 0.2), A/B/C at 6.6e28 (0.3, 1e-3, 1e-2)
#
# Disk space: runs without (or with very weak) advection write the most snapshots;
# expect up to a few GB (gzipped) per run; use local or scratch disk for <outdir>.
# Interpreter: $PYTHON if set, else python3
set -euo pipefail
OUTDIR="${1:?usage: $0 <outdir> [extra run_m51.py options]}"
shift
cd "$(dirname "$0")"
for i in $(seq 0 17); do
  "${PYTHON:-python3}" run_m51.py --index "$i" --outdir "$OUTDIR" "$@"
done
