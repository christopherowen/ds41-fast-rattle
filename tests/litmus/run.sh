#!/bin/bash
# run.sh [IMAGE]: runs every test in ptx/ with Dartagnan and every test in nvlitmus/ with nvlitmus, and compares
# each outcome with expected.txt. Exits with 0 only if all agree. Builds the image if there is none.
set -euo pipefail
cd "$(dirname "$0")"
image=${1:-ds41-ptx-litmus:3}
docker image inspect "$image" > /dev/null 2>&1 || docker build -t "$image" .

out=$(docker run --rm --name "ds41-ptx-run-$$" --label owner=ds41-rattle --network none --user 1000:1000 \
  --memory 16g --cpu-shares 256 -v "$PWD:/t:ro" "$image" -c '
judge() { # tool, test, expected outcome, outcome
  [ "$3" = "$4" ] && echo "ok      $1 $2: $4" || echo "DIFFERS $1 $2: expected $3, got $4"
}
dartagnan() { # test, expected outcome
  local out got
  out=$(java -jar $DAT3M_HOME/dartagnan/target/dartagnan.jar $DAT3M_HOME/cat/ptx-v7.5.cat /t/ptx/$1.litmus \
    --property=program_spec --bound=3 2>&1)
  case $(sed -n "s/^Result: //p" <<< "$out") in
    PASS) got=possible;; FAIL) got=never;; *) got="error: $(tail -n 2 <<< "$out" | tr "\n" " ")";;
  esac
  judge dartagnan "$1" "$2" "$got"
}
nvlitmus() { # test, expected outcome
  local out got
  out=$(python3 /opt/mixedproxy/src/test_to_alloy.py /t/nvlitmus/$1.test 2>&1)
  case $out in
    *"bad: SAT"*) got=possible;; *"bad: UNSAT"*) got=never;; *) got="error: $(tail -n 2 <<< "$out" | tr "\n" " ")";;
  esac
  judge nvlitmus "$1" "$2" "$got"
}
export -f judge dartagnan nvlitmus
for set in "ptx litmus dartagnan" "nvlitmus test nvlitmus"; do
  read -r dir suffix tool <<< "$set"
  names=$(diff <(cd /t/$dir && ls | sed -n "s/\.$suffix$//p" | sort) <(cut -d" " -f1 /t/$dir/expected.txt | sort)) ||
    echo "DIFFERS $tool: the files and expected.txt name other tests: $(grep "^[<>]" <<< "$names" | tr "\n" " ")"
  xargs -P 4 -L 1 bash -c "$tool \$0 \$1" < /t/$dir/expected.txt
done' | sort -k2)
echo "$out"
good=$(grep -c "^ok " <<< "$out" || true)
all=$(cat ptx/expected.txt nvlitmus/expected.txt | wc -l | tr -d ' ')
echo "$good of $all as expected"
[ "$good" -eq "$all" ] && ! grep -q "^DIFFERS" <<< "$out"
