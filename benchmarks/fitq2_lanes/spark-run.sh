#!/usr/bin/env bash
# spark-run.sh SECONDS ARGS... : python in the Spark expert dev image over the synced worktree ($PWD, read-only), output in $PWD/out (#1036).
set -euo pipefail
limit=$1; shift
cid=ps-fitq2-1036-$PEERSWARM_JOB_ID
trap 'docker rm -f $cid >/dev/null 2>&1 || true' EXIT; trap 'exit 143' TERM INT
mkdir -p out; chmod 777 out
nvidia-smi --query-gpu=name,compute_cap,power.limit,clocks.sm --format=csv
git log -1 --format=%H || true
docker run --rm --init --name "$cid" --network none --gpus all --memory 64g --memory-swap 64g --user "$(id -u):$(id -g)" --entrypoint "" \
  -e HOME=/tmp/h -e USER=cuteafd -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/work -v "$PWD:/work:ro" -v "$PWD/out:/out" -w /work \
  cuteafd-spark-expert-dev:tc-df1d230c237fd414 timeout -k 20 $limit python3 "$@"
