#!/usr/bin/env bash
# Build the submission archive CSF425_2026_04_Assignment-II.zip in the repository root:
#   ./scripts/package.sh
# It holds the committed files only (git archive, so .venv/, data/, .teacher/, keys and tokens
# cannot slip in), without docs/notes/ (the group's study notes), plus the checkpoints too large
# for the repository: the frozen model (best_semantic.ckpt and best_instance.ckpt, one file
# twice) and Assignment I's Mask R-CNN (best_segment.ckpt, the baseline both questions compare
# against). Everything sits in a top folder named CSF425_2026_04/.
set -euo pipefail
cd "$(dirname "$0")/.."
name=CSF425_2026_04
archive="$PWD/${name}_Assignment-II.zip"
large=(checkpoints/best_semantic.ckpt checkpoints/best_instance.ckpt checkpoints/best_segment.ckpt)
for f in "${large[@]}"; do
  [ -f "$f" ] || { echo "$f is missing" >&2; exit 1; }
done
cmp -s checkpoints/best_semantic.ckpt checkpoints/best_instance.ckpt \
  || { echo "best_semantic.ckpt and best_instance.ckpt differ: freeze again" >&2; exit 1; }
frozen=$(sed -n 's/.*"sha256": "\([0-9a-f]*\)".*/\1/p' results/plots/freeze.json)
[ "$(sha256sum checkpoints/best_instance.ckpt | cut -d' ' -f1)" = "$frozen" ] \
  || { echo "best_instance.ckpt is not the model results/plots/freeze.json records" >&2; exit 1; }
git diff --quiet HEAD || echo "note: uncommitted changes are not in the archive" >&2
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
git archive --format=tar --prefix="$name/" HEAD | tar -x -C "$work"
rm -rf "$work/$name/docs/notes"
cp "${large[@]}" "$work/$name/checkpoints/"
rm -f "$archive"
(cd "$work" && zip -qr -X "$archive" "$name")
echo "$archive: $(du -h "$archive" | cut -f1)"
