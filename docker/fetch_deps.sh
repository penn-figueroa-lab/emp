#!/usr/bin/env bash
# Usage: fetch_deps.sh <root of the emp repository>
# DEPS=head takes the newest commits, as "vcs import . < dependency.yaml" does today.
set -euo pipefail
root=$1
while read -r path name commit; do
  git clone -q "https://github.com/sunan-sun/$name.git" "$root/$path"
  if [ "${DEPS:-pinned}" != head ]; then git -C "$root/$path" checkout -q "$commit"; fi
  echo "$path $(git -C "$root/$path" rev-parse HEAD)"
done <<'LIST'
src/se3_lpvds se3_lpvds 8feff01
src/se3_elastic se3_elastic 094b5c6
src/se3_lpvds/src/lpvds lpvds 6d85f37
src/se3_lpvds/src/quaternion_ds quaternion_ds a69cc09
src/se3_lpvds/src/lpvds/src/damm damm 8489482
src/se3_lpvds/src/lpvds/src/dsopt dsopt 8ae915e
LIST
