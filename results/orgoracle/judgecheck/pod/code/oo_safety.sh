#!/usr/bin/env bash
# Safety net for the organism-oracle pilot pod. Launch detached next to oo_chain.sh:
#   (nohup setsid bash /workspace/oo/code/oo_safety.sh [CAP_MIN] [END_MARK] > /dev/null 2>&1 &)
# Stops the pod (everything on /workspace stays) when:
#   - nothing under /workspace/oo/logs, the status file or the test-environment status changed for 45 minutes (a hang);
#   - CAP_MIN minutes have passed since it started (default 1500 = 25 h);
#   - 45 minutes after END_MARK (default OO_DONE) appears in the status file, unless /workspace/oo/COLLECTED exists.
#     (END_MARK READINGS_DONE goes with oo_readings.sh; remove COLLECTED before launching it again.)
# Deletes /workspace/hf_token at OO_DONE, before any stop, and in any case 5 hours after it starts (the chain deletes it
# itself as soon as the training data is built).
K=/workspace/oo; S=$K/status; CAP_MIN=${1:-1500}; MARK=${2:-OO_DONE}; T0=$(date +%s)
mkdir -p $K/logs
stop_pod() {
  rm -f /workspace/hf_token
  echo "safety net: stopping pod ($1) $(date -u +%H:%M:%SZ)" >> $S
  export RUNPOD_API_KEY=$(tr '\0' '\n' < /proc/1/environ | grep '^RUNPOD_API_KEY=' | cut -d= -f2-)
  ID=$(tr '\0' '\n' < /proc/1/environ | grep '^RUNPOD_POD_ID=' | cut -d= -f2-)
  # GraphQL with the pod's own key first: checked on 4 Dec 2026 that this key reads its own pod there, while
  # runpodctl 1.14 (in the image) is refused with it ("Unauthorized")
  curl -sS -m 30 -H "Content-Type: application/json" -H "Authorization: Bearer $RUNPOD_API_KEY" \
    -d "{\"query\":\"mutation { podStop(input: {podId: \\\"$ID\\\"}) { id desiredStatus } }\"}" \
    https://api.runpod.io/graphql >> $K/safety.log 2>&1
  runpodctl stop pod $ID >> $K/safety.log 2>&1 || runpodctl pod stop $ID >> $K/safety.log 2>&1
  exit 0
}
echo "safety net started: cap $CAP_MIN min, hang limit 45 min, end mark $MARK $(date -u +%H:%M:%SZ)" >> $S
until grep -q "^$MARK " $S 2>/dev/null; do  # a status line that starts with the mark (st() writes "<text> <time>")
  sleep 60
  EL=$(( $(date +%s) - T0 ))
  if [ $EL -gt 18000 ] && [ -f /workspace/hf_token ]; then rm -f /workspace/hf_token; echo "safety net: token deleted (5 h limit) $(date -u +%H:%M:%SZ)" >> $S; fi
  [ $EL -gt $(( CAP_MIN * 60 )) ] && stop_pod "time cap"
  if [ $EL -gt 2700 ] && [ -z "$(find $K/logs $S /workspace/phase0/status -mmin -45 2>/dev/null | head -1)" ]; then stop_pod "no progress for 45 min"; fi
done
rm -f /workspace/hf_token
echo "safety net armed: stop in 45 min unless collected $(date -u +%H:%M:%SZ)" >> $S
for i in $(seq 45); do
  sleep 60
  [ -f $K/COLLECTED ] && exit 0
  [ $(( $(date +%s) - T0 )) -gt $(( CAP_MIN * 60 )) ] && stop_pod "time cap"
done
[ -f $K/COLLECTED ] || stop_pod "45 min after the run"
