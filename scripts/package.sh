#!/usr/bin/env bash
# Build the submission archive CSF425_2026_04_Assignment-I.zip in the repository root:
#   ./scripts/package.sh
# It holds the committed files only (git archive, so .venv/, data/, keys and tokens cannot slip
# in), without docs/notes/ and docs/PLAN.md (the group's study notes and working plan), plus
# checkpoints/best_segment.ckpt, which is too large for the repository. Everything sits in a top folder named CSF425_2026_04/.
set -euo pipefail
cd "$(dirname "$0")/.."
name=CSF425_2026_04
archive="$PWD/${name}_Assignment-I.zip"
if [ ! -f checkpoints/best_segment.ckpt ]; then
  echo "checkpoints/best_segment.ckpt is missing" >&2
  exit 1
fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
git archive --format=tar --prefix="$name/" HEAD | tar -x -C "$work"
rm -rf "$work/$name/docs/notes" "$work/$name/docs/PLAN.md"
cp checkpoints/best_segment.ckpt "$work/$name/checkpoints/"
rm -f "$archive"
(cd "$work" && zip -qr -X "$archive" "$name")
echo "$archive: $(du -h "$archive" | cut -f1)"
