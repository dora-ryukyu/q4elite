#!/system/bin/sh
# Phase 9 MTP device checks (q4elite / Snapdragon 8 Elite).
#
#   adb push scripts/bench_mtp_device.sh /data/local/tmp/q4elite/
#   adb shell "cd /data/local/tmp/q4elite && sh bench_mtp_device.sh ab"
#
# Modes:
#   ab        baseline vs --speculative-mtp 3, interleaved, with thermal readings
#   verify    T(M) of the real verify path (Q4E_BENCH_VERIFY_MTP), M=2..5
#   lossless  diff of greedy text, baseline vs MTP (batch numerics may diverge)
#   long      one 2452-token prompt run (> indexer_budget) with acceptance stats
set -u
cd /data/local/tmp/q4elite || exit 1
BIN=./q4elite
COMMON="--model-dir ./model --backend hybrid --threads 6 --io-threads 4 \
--expert-cache-mb 2048 --dsp-va-mb 1536 --hobbit-thresh 0.08 --temp 0"
MTP="--speculative-mtp 3 --mtp-file qwen4_mtp.q4e"

th() {
  echo "cpu0=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq) \
cpu6=$(cat /sys/devices/system/cpu/cpu6/cpufreq/scaling_max_freq) \
$(dumpsys battery | grep -i temperature | tr -d ' ')"
}

mode=${1:-ab}
case "$mode" in
ab)
  run() {
    tag=$1; file=$2; n=$3; extra=$4
    echo "=== $tag $(th)"
    P=$(cat "$file")
    $BIN $COMMON --prompt "$P" --max-tokens "$n" $extra 2>&1 \
      | grep -a -E 'Stats|SpecMTP|WARN|ERROR|FAIL|NaN'
  }
  run base_ja   prompt_ja.txt         32 ""
  run mtp_ja    prompt_ja.txt         32 "$MTP"
  run base_ja2  prompt_ja.txt         32 ""
  run mtp_ja2   prompt_ja.txt         32 "$MTP"
  run base_sum  prompt_summary_ja.txt 96 ""
  run mtp_sum   prompt_summary_ja.txt 96 "$MTP"
  run base_code prompt_code.txt       64 ""
  run mtp_code  prompt_code.txt       64 "$MTP"
  ;;
verify)
  echo "=== before $(th)"
  P=$(cat prompt_ja.txt)
  for M in 2 3 4 5; do
    echo "--- M=$M no-mtp"
    Q4E_BENCH_VERIFY_MTP=$M $BIN $COMMON --prompt "$P" --max-tokens 1 2>&1 | grep -a VerifyMTP
  done
  for M in 2 3 4 5; do
    echo "--- M=$M mtp"
    Q4E_BENCH_VERIFY_MTP=$M $BIN $COMMON --prompt "$P" --max-tokens 1 $MTP 2>&1 | grep -a VerifyMTP
  done
  echo "=== after $(th)"
  ;;
lossless)
  P=$(cat prompt_ja.txt)
  $BIN $COMMON --prompt "$P" --max-tokens 32 2>/dev/null | sed '/^\[Stats\]/,$d' > out_base.txt
  $BIN $COMMON --prompt "$P" --max-tokens 32 $MTP 2>/dev/null | sed '/^\[Stats\]/,$d' > out_mtp.txt
  echo '--- base'; cat out_base.txt; echo
  echo '--- mtp';  cat out_mtp.txt;  echo
  echo '--- diff'
  if diff out_base.txt out_mtp.txt; then echo IDENTICAL; else echo DIFFER; fi
  ;;
long)
  echo "=== before $(th)"
  P=$(cat prompt_2k_ja.txt)
  $BIN $COMMON --prompt "$P" --max-tokens 32 $MTP 2>&1 \
    | grep -a -E 'Stats|SpecMTP|WARN|ERROR|FAIL|NaN|desync'
  echo "=== after $(th)"
  ;;
*)
  echo "usage: $0 [ab|verify|lossless|long]"
  exit 1
  ;;
esac
