#!/usr/bin/env bash
# Download the PCB DSLR dataset (Pramerdorfer and Kampel, MVA 2015; Zenodo record 3886553,
# CC BY 4.0): eight zips, about 6.2 GB, each checked against Zenodo's MD5 and unzipped to
# part_1 .. part_8. It is the Assignment II target domain, used only for inference.
#
#   ./scripts/fetch_dslr.sh [dest]        (default data/raw/pcb_dslr)
set -euo pipefail
dest="${1:-data/raw/pcb_dslr}"
mkdir -p "$dest"
cd "$dest"
md5=(
  480cbb572441f2b6fb013db965d3d4a1
  8df69ce61a65b92aee058197453b594d
  b1288448f60e4e06d14ba5a14ccafb96
  fc02ff0ff932c6774dd0136b4330f4f8
  49f24f8b4d622cd601cb058cfe49e78c
  5c7c3a63d487069419d95040c998da71
  698245b24a835ca10da07b4665e90e84
  e02e2e5cf2b088d5d0bab4bfa9cd7fad
)
for i in $(seq 1 8); do
  f="cvl_pcb_dslr_$i.zip"
  if ! echo "${md5[i - 1]}  $f" | md5sum -c --quiet - 2>/dev/null; then
    curl -L --fail --retry 5 -C - -o "$f" "https://zenodo.org/records/3886553/files/$f?download=1"
    echo "${md5[i - 1]}  $f" | md5sum -c -
  fi
  # -DD stamps the files with today's date, so a scratch purge counts from the download.
  unzip -q -o -DD "$f" -d "part_$i"
done
