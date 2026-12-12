#!/bin/bash
# Quick test on one node (a few minutes): the 15 runs of Random, seed 0, in the three frameworks.
# Launch, from the repository root: sbatch slurm/test.slurm      Result: last lines of logs/test_<job>.out ("quick test: 15/15 runs, PASSED")
#SBATCH --job-name=mlquacq_test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --output=logs/test_%j.out
# Set your partition (and your account: remove one # from the account line).
#SBATCH --partition=compute
##SBATCH --account=YOUR_ACCOUNT
cd "$SLURM_SUBMIT_DIR"
if [ -s modules.txt ] && type module >/dev/null 2>&1; then module load $(tr ':' ' ' < modules.txt); fi
source env/bin/activate
python -m mlquacq run-slice --test-only --out results_test
