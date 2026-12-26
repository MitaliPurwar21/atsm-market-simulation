# Training on Zaratan

[Zaratan](https://hpcc.umd.edu/home/clusters/zaratan/) is the University of
Maryland's high-performance computing cluster. The scripts request one NVIDIA
A100 (40 GB) per run.

> **GPU training is currently disabled.** The GPU market has not been updated with
> the corrections made to the CPU market (market makers that quote around the
> fundamental price, fill tracking, order expiry) and arranges some observations
> differently. `train.py --gpu-env` stops with an error until both versions match.

## Setup

Access requires membership in an allocation held by a faculty member. Log in from
the campus network or VPN; Duo confirmation is required.

```bash
ssh <directory-id>@login.zaratan.umd.edu
cd /scratch/zt1/project/<project>/user/$USER
git clone <repository-url> atsm
cd atsm
bash scripts/zaratan/setup_env.sh
```

If the default Python module is older than 3.11, choose another one from
`module avail python` and pass it to every command, for example
`export PYTHON_MODULE=python/<version>`.

All jobs must be submitted from the repository directory. Replace `<allocation>`
with the Slurm account name of the allocation, such as `project-aac`.

## Test job

```bash
sbatch --account=<allocation> scripts/zaratan/smoke.sbatch
```

The job runs five full-size iterations. `logs/smoke-<job>.log` shows the time
per iteration and `logs/smoke-gpu-<job>.csv` the GPU memory in use. If the job
runs out of memory, submit it again with `GPU_BATCH_SIZE=128`. Use the same value
for all training runs.

The scripts have not been run on Zaratan yet, so complete this job before
starting longer ones.

## Training and evaluation

```bash
# Three conditions, one seed
sbatch --account=<allocation> scripts/zaratan/train.sbatch

# Three conditions, five seeds, at most three jobs at a time
sbatch --account=<allocation> --array=0-14%3 scripts/zaratan/train.sbatch

# After training: evaluation and figures, CPU only
sbatch --account=<allocation> scripts/zaratan/evaluate.sbatch
```

A run that reaches its time limit continues from its latest checkpoint when the
same command is submitted again. Finished runs exit immediately.

## Compute budget

An A100 costs 48 service units (SU) per hour, plus the CPU cores of the job. A
developmental allocation provides 50,000 SU per year. The original project
measured 1.1 minutes per iteration on an NVIDIA L40S with 512 parallel markets.
At that speed, 1,000 iterations take 18 hours or about 900 SU, and the full
matrix of 15 runs about 14,000 SU. Repeat the calculation with the time per
iteration of the test job before submitting the full matrix.

Scratch storage is not backed up. Copy `checkpoints/*/final.pt`,
`checkpoints/*/history.csv` and `results/` elsewhere when the runs are complete.

## Useful commands

```bash
squeue -u $USER             # state of submitted jobs
tail -f logs/train-*.log    # training progress
scancel <job>               # cancel a job
```
