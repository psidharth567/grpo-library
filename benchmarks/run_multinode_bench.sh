#!/usr/bin/env bash
# Multi-node GRPO run: one container per node (host network + InfiniBand), a Ray cluster
# spanning them (`ray start --head` on the first node, `ray start --address` on the rest),
# then `grpo-lib train` on the head with distributed.nnodes = number of nodes.
# Same image / env / config handling / phases.json output as run_phase_bench.sh.
#
# Usage (from any host that can `ssh` to the nodes and sees DATA_ROOT):
#   NODES="node-a node-b" \
#     benchmarks/run_multinode_bench.sh <name> <config.yaml> [moe|qwen] [extra docker args...]
# Env:
#   NODES        space-separated hostnames; first = Ray head + trainer driver (required)
#   IMG          image tag (default grpo-library:latest); must exist on every node
#   REPO         grpo-library mounted read-only over /opt/toolkit/grpo-library (default: this checkout)
#   DATA_ROOT    host dir mounted at the same path in the container; must hold OUT and HF_HOME
#                (shared storage for multi-node). Default: parent of this checkout
#   HF_HOME      Hugging Face cache (default: $DATA_ROOT/hf-cache)
#   OUT          results root (default: $DATA_ROOT/bench-results)
#   STEPS        override training.max_steps (and total_epochs)
#   RESUME_FROM  copy this checkpoint dir (global_step_*/latest_checkpointed_iteration.txt) in first
#   IFACE        TCP interface for Ray/NCCL bootstrap/Gloo (default eno1)
#   RAY_PORT     Ray GCS port on the head (default 6389)
#   RAY_NUM_CPUS CPUs each node advertises to Ray (default 32, as single node)
#   GPUS_PER_NODE (default 8; must equal distributed.n_gpus_per_node)
#   NCCL_IB_HCA  default: every HCA whose port 1 link_layer is InfiniBand on the head node
#   NCCL_DEBUG   default WARN; INFO (+ NCCL_DEBUG_SUBSYS=INIT,NET) logs the transport (NET/IB vs NET/Socket)
#   FORCE=1      launch even if a node already has GPU compute processes
#   HOST_ARGS_<host>  extra docker args for one node only ('-' -> '_' in the name), e.g.
#                HOST_ARGS_node_b="-e NCCL_P2P_DISABLE=1" for a node with broken P2P
# Extra docker args are applied to every container (GRPO_* env also reaches workers via Ray).
set -euo pipefail

NAME="$1"; CONFIG="$2"; GRPO_ENV_ARG="${3:-moe}"; shift 3 || shift $#
EXTRA=("$@")
read -r -a NODE_LIST <<< "${NODES:?set NODES=\"host1 host2 ...\"}"
NN=${#NODE_LIST[@]}
HEAD="${NODE_LIST[0]}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="${REPO:-${HERE}}"
IMG="${IMG:-grpo-library:latest}"
DATA_ROOT="${DATA_ROOT:-$(cd "${REPO}/.." && pwd)}"
OUT="${OUT:-${DATA_ROOT}/bench-results}"
HF_HOME="${HF_HOME:-${DATA_ROOT}/hf-cache}"
RUN_DIR="${OUT}/${NAME}"
IFACE="${IFACE:-eno1}"
RAY_PORT="${RAY_PORT:-6389}"
RAY_CPUS="${RAY_NUM_CPUS:-32}"
GPN="${GPUS_PER_NODE:-8}"
CNAME="grpo-mn-${NAME}"
PY=/usr/bin/python3
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15)

# --- preflight: image present, GPUs free, interface IPs -------------------------------
declare -A IP
for n in "${NODE_LIST[@]}"; do
  "${SSH[@]}" "$n" "docker image inspect ${IMG} >/dev/null" || { echo "image ${IMG} missing on $n (docker load -i <tar>)"; exit 2; }
  busy=$("${SSH[@]}" "$n" "nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader" || true)
  if [[ -n "${busy}" && "${FORCE:-0}" != "1" ]]; then echo "GPU compute processes on $n (FORCE=1 to ignore):"; echo "${busy}"; exit 3; fi
  IP[$n]=$("${SSH[@]}" "$n" "ip -4 -o addr show ${IFACE} | awk '{print \$4}' | cut -d/ -f1 | head -1")
  [[ -n "${IP[$n]}" ]] || { echo "no IPv4 on ${IFACE} on $n"; exit 2; }
  "${SSH[@]}" "$n" "docker rm -f ${CNAME} >/dev/null 2>&1 || true"
done
HEAD_IP="${IP[$HEAD]}"
if [[ -z "${NCCL_IB_HCA:-}" ]]; then
  NCCL_IB_HCA=$("${SSH[@]}" "$HEAD" 'for d in /sys/class/infiniband/*; do [[ "$(cat $d/ports/1/link_layer 2>/dev/null)" == InfiniBand ]] && printf "%s," "$(basename $d)"; done; true' | sed 's/,$//')
fi
NCCL_IB_HCA="${NCCL_IB_HCA:+=${NCCL_IB_HCA#=}}"   # '=' prefix: exact HCA names (no prefix match)

# --- config: same rewrite as run_phase_bench.sh, plus distributed.nnodes ----------------
if ! rm -rf "${RUN_DIR}" 2>/dev/null; then  # root-owned files from a previous run: move aside, delete via docker
  OLD="${RUN_DIR}.old.$$"; mv "${RUN_DIR}" "${OLD}"
  "${SSH[@]}" "${HEAD}" "docker run --rm -v ${DATA_ROOT}:${DATA_ROOT} --entrypoint rm ${IMG} -rf ${OLD}" || true
fi
mkdir -p "${RUN_DIR}" "${HF_HOME}"
export HF_HOME
CFG_OUT="${RUN_DIR}/config.yaml"
"${PY}" - "${CONFIG}" "${CFG_OUT}" "${RUN_DIR}" "${STEPS:-}" "${NN}" "${GPN}" <<'PY'
import os, re, sys
src, dst, run_dir, steps, nn, gpn = sys.argv[1:7]
text = open(src).read()
text = re.sub(r"(?m)^(\s*)output_dir:.*$", rf"\1output_dir: {run_dir}/ckpt", text)
text = re.sub(r"(?m)^(\s*)cache_dir: (.*prepared.*)$", rf"\1cache_dir: {run_dir}/prepared", text)
text = re.sub(r"(?m)^(\s*)cache_dir: .*huggingface.*$", rf"\1cache_dir: {os.environ['HF_HOME']}", text)
text = re.sub(r"(?m)^run_name:.*$", f"run_name: {run_dir.rstrip('/').split('/')[-1]}", text)
if steps:
    text = re.sub(r"(?m)^(\s*)max_steps:.*$", rf"\1max_steps: {steps}", text)
    text = re.sub(r"(?m)^(\s*)total_epochs:.*$", rf"\1total_epochs: {steps}", text)
if re.search(r"(?m)^\s+nnodes:", text):
    text = re.sub(r"(?m)^(\s+)nnodes:.*$", rf"\1nnodes: {nn}", text)
elif re.search(r"(?m)^distributed:", text):
    text = re.sub(r"(?m)^distributed:\s*$", f"distributed:\n  nnodes: {nn}", text)
else:
    text += f"\ndistributed:\n  nnodes: {nn}\n  n_gpus_per_node: {gpn}\n"
open(dst, "w").write(text)
PY
if [[ -n "${RESUME_FROM:-}" ]]; then
  mkdir -p "${RUN_DIR}/ckpt" && cp -r "${RESUME_FROM}"/global_step_* "${RESUME_FROM}"/latest_checkpointed_iteration.txt "${RUN_DIR}/ckpt/"
fi
LOG="${RUN_DIR}/train.log"
for n in "${NODE_LIST[@]}"; do v="HOST_ARGS_${n//-/_}"; [[ -n "${!v:-}" ]] && echo "host args $n: ${!v}" >> "${LOG}.hdr"; done
echo "=== ${NAME} nodes=${NODE_LIST[*]} head=${HEAD_IP}:${RAY_PORT} img=${IMG} repo=${REPO} env=${GRPO_ENV_ARG} iface=${IFACE} ib_hca=${NCCL_IB_HCA} extra=${EXTRA[*]:-} ===" | tee "${LOG}"
[[ -f "${LOG}.hdr" ]] && cat "${LOG}.hdr" | tee -a "${LOG}" && rm -f "${LOG}.hdr"

cleanup() {
  set +e; [[ -n "${LOG_PID:-}" ]] && kill "${LOG_PID}" 2>/dev/null
  for n in "${NODE_LIST[@]}"; do
    "${SSH[@]}" "$n" "docker logs ${CNAME} > ${RUN_DIR}/container-\$(hostname).log 2>&1; docker rm -f ${CNAME} >/dev/null 2>&1" || true
  done
}
trap cleanup EXIT
trap "exit 130" INT TERM HUP   # make kill/Ctrl-C run the EXIT cleanup

# --- containers -----------------------------------------------------------------------
# Host network (Ray/NCCL bootstrap on ${IFACE}), IB verbs devices + pinned memory for NCCL/IB.
DOCKER=(docker run -d --name "${CNAME}" --gpus all --network host --ipc=host --shm-size=32g
  --device=/dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1 --ulimit stack=67108864
  -v ${DATA_ROOT}:${DATA_ROOT} -v "${REPO}:/opt/toolkit/grpo-library:ro"
  -e GRPO_ENV="${GRPO_ENV_ARG}" -e HF_HOME="${HF_HOME}" -w /opt/toolkit/grpo-library
  -e RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
  -e PYTORCH_ALLOC_CONF=expandable_segments:True
  -e GRPO_DISABLE_CUSTOM_ALL_REDUCE=1
  -e GRPO_UPDATE_BUCKET_MB=8192
  -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_cache
  -e TRITON_CACHE_DIR=/tmp/triton_cache
  -e NCCL_SOCKET_IFNAME="${IFACE}" -e GLOO_SOCKET_IFNAME="${IFACE}" -e TP_SOCKET_IFNAME="${IFACE}"
  -e NCCL_IB_HCA="${NCCL_IB_HCA}"
  -e NCCL_DEBUG="${NCCL_DEBUG:-WARN}" ${NCCL_DEBUG_SUBSYS:+-e NCCL_DEBUG_SUBSYS=${NCCL_DEBUG_SUBSYS}}
  "${EXTRA[@]}")
q() { printf '%q ' "$@"; }
docker_cmd() {  # docker run ... for node $1 (common args + HOST_ARGS_<node> + image)
  local v="HOST_ARGS_${1//-/_}"; local -a ha=(); read -r -a ha <<< "${!v:-}"
  q "${DOCKER[@]}" "${ha[@]}" "${IMG}"
}
RAY_COMMON="--num-cpus=${RAY_CPUS} --num-gpus=${GPN} --disable-usage-stats"

# Head: start Ray, wait for all nodes, prepare data, train, stop Ray. Exit code = train's.
HEAD_CMD="ray start --head --node-ip-address=${HEAD_IP} --port=${RAY_PORT} --include-dashboard=false ${RAY_COMMON} || exit 90
export RAY_ADDRESS=${HEAD_IP}:${RAY_PORT}
python - <<'EOF' || exit 91
import time, ray
ray.init(address='auto', logging_level='ERROR')
want, t0 = ${NN}, time.time()
while True:
    alive = [n for n in ray.nodes() if n['Alive'] and n['Resources'].get('GPU', 0) > 0]
    print(f'[multinode] {len(alive)}/{want} GPU nodes in the Ray cluster', flush=True)
    if len(alive) >= want: break
    if time.time() - t0 > 900: raise SystemExit('timed out waiting for Ray worker nodes')
    time.sleep(10)
EOF
grpo-lib prepare-data --config ${CFG_OUT} && grpo-lib train --config ${CFG_OUT}; ec=\$?
ray stop --force >/dev/null 2>&1; exit \$ec"
"${SSH[@]}" "$HEAD" "$(docker_cmd "$HEAD") bash -c $(printf '%q' "${HEAD_CMD}")" >/dev/null
for n in "${NODE_LIST[@]:1}"; do
  W_CMD="for i in \$(seq 90); do ray start --address=${HEAD_IP}:${RAY_PORT} --node-ip-address=${IP[$n]} ${RAY_COMMON} && exec sleep infinity; ray stop --force >/dev/null 2>&1; sleep 10; done; exit 92"
  "${SSH[@]}" "$n" "$(docker_cmd "$n") bash -c $(printf '%q' "${W_CMD}")" >/dev/null
done

set +e
# Follow the head's log in the background: `wait` is interruptible, so kill/Ctrl-C reaches cleanup.
( "${SSH[@]}" "$HEAD" "docker logs -f ${CNAME}" 2>&1 | awk '{ print strftime("[%H:%M:%S]"), $0; fflush() }' >> "${LOG}" ) &
LOG_PID=$!
wait "${LOG_PID}"
EC=$("${SSH[@]}" "$HEAD" "docker wait ${CNAME}" 2>/dev/null || echo 99)
set -e
echo "EXIT_CODE:${EC}" | tee -a "${LOG}"
"${PY}" "${HERE}/benchmarks/parse_phase_log.py" "${LOG}" | tee "${RUN_DIR}/phases.json"
exit "${EC}"
