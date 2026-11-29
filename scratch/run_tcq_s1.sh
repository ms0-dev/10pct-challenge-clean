#!/bin/sh
set -e
rm -rf /home/boxd/art_s1_g128 /home/boxd/art_tcq_s1
/home/boxd/10pct-challenge/venv/bin/python /home/boxd/10pct-challenge/src/build_tcq_bcos.py \
  --out /home/boxd/art_tcq_s1 \
  --cal-cache /home/boxd/act_bfcl16.pt \
  --teach /home/boxd/exam/teach_bfcl.jsonl \
  --schedule s1 \
  --nonexp-group 64 \
  --n-states 16 \
  --tcq-device cpu
du -sb /home/boxd/art_tcq_s1
/home/boxd/10pct-challenge/venv/bin/python /home/boxd/eval_local.py \
  --artifact /home/boxd/art_tcq_s1 \
  --data /home/boxd/exam/teach_bfcl.jsonl \
  --out /home/boxd/teach_tcq_s1.json \
  --batch 16 \
  --max-new 96
