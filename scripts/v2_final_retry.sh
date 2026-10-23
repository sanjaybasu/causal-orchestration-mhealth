#!/bin/zsh
# After the final run: re-run only failed patients with a larger gpt-oss output limit, then grade the new rows.
cd "$(dirname "$0")/.."
until grep -q "final done" results/v2_final_grade.log 2>/dev/null; do sleep 600; done
sed -i '' 's/VERIFIER_SETTINGS = {"num_predict": 1024, "think": "low"}/VERIFIER_SETTINGS = {"num_predict": 2048, "think": "low"}/' scripts/v2_pipeline.py
for v in none race; do
  for i in 0 1 2; do python3 scripts/v2_run.py --set final --run v2_final --swap $v --shard $i/3 > results/v2_final_retry_${v}_shard$i.log 2>&1 & done; wait
done
sed -i '' 's/"gpt-oss:20b", {"num_predict": 1024, "think": "low"}/"gpt-oss:20b", {"num_predict": 2048, "think": "low"}/' scripts/v2_grader.py
python3 scripts/v2_grader.py --run v2_final --grade >> results/v2_final_grade.log 2>&1
python3 scripts/v2_grader.py --run v2_final --variant race --grade >> results/v2_final_grade.log 2>&1
python3 scripts/v2_grader.py --run v2_final --agreement > results/v2_final_agreement.log 2>&1
echo "retry done $(date)" >> results/v2_final_grade.log
