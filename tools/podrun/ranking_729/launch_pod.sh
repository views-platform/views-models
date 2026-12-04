#!/bin/bash
# Run on the operator's laptop: prepares ONE pod for ONE seed pair and starts it.
# Usage: launch_pod.sh <seed> <host> <port>      e.g. launch_pod.sh calm 216.81.151.70 11450
# Sends only the data-server netrc entry (no W&B, no Appwrite), caps the runner's zstd -T0 at 16
# threads (a 128-core box truncated the archive, #558 addendum), clones views-models at the
# pinned commit, uploads the driver and helpers, starts the driver detached.
set -euo pipefail
SEED=$1; HOST=$2; PORT=$3; COMMIT=${COMMIT:-6946609d}
HERE=$(cd "$(dirname "$0")" && pwd)
P="ssh -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -p $PORT -i $HOME/.ssh/id_ed25519 root@$HOST"
$P 'test ! -e /workspace/views-models || { echo "NOT A FRESH POD: /workspace/views-models exists"; exit 1; }'
python3 - <<'EOF' | $P 'umask 077; cat > /root/.netrc; chmod 600 /root/.netrc; grep -q wandb /root/.netrc && echo WANDB_PRESENT || echo "netrc: $(grep -c ^machine /root/.netrc) machine, no wandb"'
import netrc, os
n = netrc.netrc(os.path.expanduser("~/.netrc"))
for host, (login, account, password) in n.hosts.items():
    if "wandb" in host: continue
    print(f"machine {host}\nlogin {login}\npassword {password}")
EOF
$P 'cat > /usr/local/bin/zstd; chmod +x /usr/local/bin/zstd' <<'Z'
#!/bin/bash
args=()
for a in "$@"; do [ "$a" = "-T0" ] && a="-T16"; args+=("$a"); done
exec /usr/bin/zstd "${args[@]}"
Z
scp -q -P "$PORT" -i "$HOME/.ssh/id_ed25519" "$HERE/realrun_driver.sh" "$HERE/data_fingerprint.py" "$HERE/extract_step1.py" "root@$HOST:/workspace/"
$P "git clone -q https://github.com/views-platform/views-models.git /workspace/views-models && git -C /workspace/views-models checkout -q $COMMIT && echo \"clone at \$(git -C /workspace/views-models log -1 --format=%h)\"; chmod +x /workspace/realrun_driver.sh; nproc; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"
timeout 25 ssh -n -o ConnectTimeout=20 -p "$PORT" -i "$HOME/.ssh/id_ed25519" "root@$HOST" "cd /workspace && setsid -f bash -c '/workspace/realrun_driver.sh $SEED > /workspace/realrun_driver.out 2>&1 < /dev/null' > /dev/null 2>&1 < /dev/null" || true
sleep 5; $P "cat /workspace/deliver/REALRUN_${SEED}.log"
