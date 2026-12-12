#!/bin/bash
# Full campaign: 16 array tasks = 16 whole nodes; each node runs its share with 56 runs in parallel (one per core).
# Launch, from the repository root: sbatch slurm/campaign.slurm
# Resume after a crash or a time limit: wait until squeue is empty, then submit the same command again.
#SBATCH --job-name=mlquacq
#SBATCH --array=0-15
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --exclusive
#SBATCH --time=24:00:00
#SBATCH --output=logs/mlquacq_%A_%a.out
# Set your partition (and your account: remove one # from the account line).
#SBATCH --partition=compute
##SBATCH --account=YOUR_ACCOUNT
cd "$SLURM_SUBMIT_DIR"
if [ -s modules.txt ] && type module >/dev/null 2>&1; then module load $(tr ':' ' ' < modules.txt); fi
source env/bin/activate
python -m mlquacq run-slice --out results --workers "${SLURM_CPUS_PER_TASK:-56}"
