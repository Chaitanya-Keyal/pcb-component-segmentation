# Sourced by the Exercise 2 jobs. The shared filesystem reads one big file quickly but each
# small file slowly (about 0.15 s each), so the training tiles are packed once into
#   tar -cf data/interim/tiles_train.tar -C data/interim/tiles train
# and unpacked to the node's own disk at the start of every job; TILES points the trainer there.
local_dir="/tmp/${USER}_${SLURM_JOB_ID}"
mkdir -p "$local_dir"
trap 'rm -rf "$local_dir"' EXIT
tar -xf data/interim/tiles_train.tar -C "$local_dir"
export TILES="$local_dir/train"
