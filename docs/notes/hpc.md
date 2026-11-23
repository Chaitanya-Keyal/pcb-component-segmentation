# Compute: HPC, Slurm, CUDA

## In short

Training runs on the institute's HPC through Slurm: half of one RTX PRO 6000, one job at a time,
12 hours per job, nothing heavy on the login node. The account is shared by the group, so no
personal credentials live there. Jobs checkpoint every epoch and resume, all trials go into one
job so the GPU is not lost between them, and Exercise 2 copies its tiles to the node's own disk
because the shared filesystem is slow with small files.

## uv

Python package manager. `pyproject.toml` lists dependencies, `uv.lock` pins exact versions so
anyone gets the same environment. PyTorch comes as two extras: `cpu` for laptops (about 200 MB)
and `cu130` for the HPC GPU; the default PyPI build bundles CUDA and is about 6 GB.

## The HPC (Slurm)

- You log in to a **login node**. It has no GPU. Never train there.
- You submit a **job** with `sbatch`, describing what resources you need. **Slurm** queues it and
  runs it on a GPU node when resources free up.
- Our limits: half of one RTX Pro 6000 (shared via **MPS**, which splits one GPU between users),
  4 CPU cores, 80 GB RAM, one job at a time, 12 hours per GPU job by policy (Slurm itself
  allows 2 days), default 30 minutes if you forget `--time`.
- Our working copy lives in `~/CSF425_2026_04` (home: backed up, never purged). `/scratch`
  only holds uv's download cache, since it is wiped 15 days after files last change.
- The account is shared by all six of us: same Linux user, same key. File permissions protect us
  from other groups (our dirs are 700/750) but not from each other. So no personal credentials
  live on the HPC, the GitHub deploy key is read-only, and important checkpoints get copied off.

## CUDA, and why the PyTorch build matters

- **CUDA** is NVIDIA's layer that lets programs run maths on the GPU. PyTorch has to be compiled
  against a CUDA version, and that version has to support your GPU.
- Our GPU is a **Blackwell** (RTX PRO 6000), a new architecture. Only PyTorch builds for CUDA
  12.8 or newer know how to use it. An older build installs fine and then fails or silently runs
  on CPU.
- The **driver** on the machine sets the ceiling: driver 580 supports up to CUDA 13.0. We use
  the cu130 build, which also has the same PyTorch version (2.14) as the laptop CPU build, so a
  model behaves the same on both.

## What "half a GPU" means in practice (MPS)

MPS lets several jobs share one GPU. Ours is capped at:

- **50% of the compute units**: training runs roughly half as fast as on a whole GPU.
- **47 GB of GPU memory**: this limits **batch size**, the number of images processed together
  in one step. Bigger batches train faster and more stably but need more memory. 47 GB is
  generous for our models, so memory is not the constraint; compute and CPUs are.

## Checkpoints

A saved copy of the model's weights. Save regularly so a killed job can **resume**, and keep the
**best** one by validation score so a run that later gets worse does not lose the good version.

## Slurm jobs

A **Slurm job** is a request to the HPC scheduler to run a script with given resources (CPUs,
GPU share, memory, time limit) on a compute node. `srun` waits for the result; `sbatch` submits
it to run on its own, even after you log out.

## HPC rules (from the Sharanga usage policy and FAQs)

- **No code on the login node**: "Codes running on login nodes will be terminated automatically."
  Installing packages and transferring files are fine there; anything that computes goes
  through Slurm. This is why the first dataset download died.
- **GPU jobs: 12 hours max** by policy (Slurm itself would allow 2 days). Training must save
  checkpoints and resume.
- **/home**: 40 GiB, backed up daily, kept 30 days. Check with `usertools quota info`.
- **/scratch**: unlimited but deleted 15 days after last modification, no backups.
- CPU jobs use at least 4 cores, in multiples of 4.
- No Docker (Apptainer instead), no GUI or X forwarding to compute nodes.
- Acknowledgement text if HPC use is cited: "The authors gratefully acknowledge the computing
  time provided on the high performance computing facility, Sharanga, at the Birla Institute of
  Technology and Science - Pilani, Hyderabad Campus."

## Running training jobs

- `sbatch scripts/slurm/train_cls.sh --model <name>` submits one trial. Output goes to
  `logs/<job name>-<job id>.out`; create `logs/` first, since Slurm does not.
- Pretrained weights are downloaded once on the login node with `./scripts/fetch_weights.sh`
  (downloading files is allowed there, running code is not). They land in
  `~/.cache/torch/hub/checkpoints`, where torchvision looks before trying the internet, which
  GPU nodes may not have.
- The GPUs are shared by every course group, so a job can wait in the queue (`squeue` shows
  `PD (Resources)`) before it starts.

## Many small files are slow

The shared filesystem streams one large file at about 86 MB/s but takes about 0.15 s per small
file, so a job reading thousands of 400 KB tiles starves the GPU (one check managed 3 tiles a
second, training needs about 30). Exercise 2 packs its tiles into one tar and unpacks it to the
node's own disk at the start of every job (`scripts/slurm/stage_tiles.sh`). Unit tests are run
on the laptop before pushing, not in GPU jobs: they take seconds there.

## Keeping queue waits small

The course QOS allows each account half of one GPU (`gres/mps=50`) and no whole GPUs. All six of
us share one account, so the group runs **one job at a time**, and every new job waits in the
queue again. What we do about it:

1. **Several trials per job.** Work inside a running job never re-queues, so one job trains a
   list of models one after another.
2. **Keep the slot inside one job.** When our job ends, its GPU is briefly completely free,
   and a waiting whole-GPU research job takes it (this cost us a wait of up to 15 hours once).
   A chained job (`--dependency`) does not prevent that: it only becomes eligible after the
   first ends, with no age priority. So related work goes into one job, and when a later step
   depends on earlier results, a rule is agreed in advance and the job applies it
   (`scripts/pick_final.py`). Chaining is kept for work that genuinely needs a human review.
3. **The next job is always queued.** `--dependency=afterany:<job id>` (or `afterok`, which
   also needs the first job to succeed) makes a job eligible the moment the previous one ends.
   It still competes for the freed slot, but it is already first in line and nobody has to be
   awake to submit it. Time spent waiting on a dependency does not count toward the job's age
   priority. Only chain a job whose settings do not depend on the previous job's results.
   Otherwise submit it and hold it (`scontrol hold <id>`), then `scontrol release <id>` once the
   results are checked, so bad runs do not spend GPU hours and priority.
4. **No wasted GPU time.** Priority comes mostly from fairshare, which drops as we use GPU hours,
   so bugs are caught on CPU locally before a job is submitted, and there are no idle interactive
   sessions.
5. **Tight time limits**, about twice the expected runtime: a short job can be slotted into gaps
   before a large job starts (backfill).
6. **Small GPU share for data jobs.** Every job under our QOS must request a GPU share; one
   that names the course QOS without `--gres=mps:...` is rejected. Data preparation uses only
   CPUs, so it requests `--gres=mps:10` (a 10% slice), which can fit on a GPU with a little
   room left where a 50% share would not.
7. **Check in an environment built like the job's.** The HPC environment is synced without the
   development tools (`uv sync --extra cu130 --group data`). A package that only those tools
   bring in is there on a laptop and missing in the job: Assignment II's first job stopped at
   `import scipy` for that reason and lost its slot. So before submitting: sync a copy the same
   way (`--extra cpu --group data`), import every script the job calls, and run the trainer's
   `--probe` there.
8. **The job asks Python for its steps, one at a time** (`scripts/slurm/a2_steps.sh`,
   `scripts/a2_runs.py`). Bash reads a script while it runs it, so a job's shell script must
   never change under it. A Python file is read when its step starts, so later steps can
   still be fixed, and new ones added after the step that is running, and pulled while it
   trains, without queueing again. A step must not be moved or removed before the running one:
   the job asks for each number once, so the rest would shift and one step would be skipped
   until the next job.
9. **A failed job keeps its slot for a while.** The first time the probe, a training run or
   the step list fails, the job waits up to 30 minutes: fix the cause, pull, then
   `touch logs/retry` and it starts its steps again (finished ones are skipped, a run cut short
   resumes). Idle time costs priority like training does, hence the limit and only one wait per
   start. It only helps while someone watches the log.

Useful commands: `squeue -u csisdl_04` (our jobs), `squeue -p gpu_rtx_pro_6000_6_csis_hyd` (the
whole partition), `sprio -p gpu_rtx_pro_6000_6_csis_hyd` (who goes first),
`sacct -u csisdl_04 -X -S today` (finished jobs), `scontrol update JobId=<id> JobName=<name>`,
`scancel <id>`.

## Using the rest of a running job's time

A batch job ends when its script ends, and a new job can wait a day in the queue. The job
script runs its steps through `bash scripts/slurm/a2_steps.sh`, and bash reads a script as it
goes, not all at once. So lines appended to that file while the job runs (with `cat >>`, which
writes to the same file; an editor would write a new file that bash never sees) run after the
last step. We appended a bounded wait: up to 90 minutes for a flag file, then a script that made
the DSLR outputs with the newly frozen checkpoint, and the job released the GPU when it was
done. The step file was put back with `git checkout` once the job had ended. Only for our own
job, within its time limit.
