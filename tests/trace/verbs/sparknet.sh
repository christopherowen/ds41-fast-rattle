#!/bin/bash
# sparknet.sh SPARKNET OUT, in a container: builds the library of SPARKNET, the tree of dgx-spark-networking at v0.8.0,
# against the stand-in for libibverbs that is in OUT already, and what writes down the calls to it.
set -e
here=$(cd "$(dirname "$0")" && pwd); sparknet=$1; out=$2
# As its own Makefile does it, but with the header of the stand-in.
for file in _roce_proxy _roce_config; do
    gcc -O2 -g -std=gnu11 -Wall -Wextra -Werror -fPIC -I"$sparknet/include" -I"$here" \
        -c "$sparknet/sparknet/oneshot/$file.c" -o "$out/$file.o"
done
gcc -shared "$out/_roce_proxy.o" "$out/_roce_config.o" -L"$out" -l:libibverbs.so.1 -lpthread -o "$out/sparknet_real.so"
# The same with threads that a test can hold: `held.py`.
python3 "$here/held.py" "$sparknet/sparknet/oneshot/_roce_proxy.c" "$out/held.c"
gcc -O2 -g -std=gnu11 -Wall -Wextra -Werror -fPIC -I"$sparknet/include" -I"$here" -c "$out/held.c" -o "$out/held.o"
gcc -shared "$out/held.o" "$out/_roce_config.o" -L"$out" -l:libibverbs.so.1 -lpthread -o "$out/sparknet_held.so"
g++ -std=c++17 -O2 -g -Wall -Wextra -I"$here" -shared -fPIC -I"$sparknet/include" "$here/sparknet_log.cpp" -ldl \
    -Wl,-soname,libsparknet_roce.so -o "$out/libsparknet_roce.so"
