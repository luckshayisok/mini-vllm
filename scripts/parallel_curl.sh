#!/usr/bin/env bash
# Phase 6 check: N parallel `curl` SSE streams against the server; every one must end in [DONE].
#   bash scripts/parallel_curl.sh [N] [base_url]
N=${1:-50}
BASE=${2:-http://127.0.0.1:8000}
DIR=$(mktemp -d)
start=$(date +%s.%N)
for i in $(seq 1 "$N"); do
  curl -sN "$BASE/v1/chat/completions" -H "Content-Type: application/json" \
    -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Write a short poem about request number $i.\"}],\"max_tokens\":96,\"temperature\":0.7,\"stream\":true}" \
    > "$DIR/$i.txt" &
done
wait
end=$(date +%s.%N)
ok=0
for i in $(seq 1 "$N"); do
  if grep -q "data: \[DONE\]" "$DIR/$i.txt"; then ok=$((ok + 1)); fi
done
chunks=$(cat "$DIR"/*.txt | grep -c '"content"')
echo "$ok/$N streams completed with [DONE], $chunks content chunks in $(echo "$end - $start" | bc 2>/dev/null || python -c "print(round($end-$start,2))")s"
echo "--- sample stream #1 (text only):"
grep -o '"content": "[^"]*"' "$DIR/1.txt" | sed 's/"content": "//; s/"$//' | tr -d '\n'; echo
rm -rf "$DIR"
[ "$ok" -eq "$N" ]
