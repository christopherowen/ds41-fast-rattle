#!/bin/bash
# tables.sh PROGRAMS FOLDER [TOKENS]: tables of the Engram for movers that a test starts. They have the rows of so many
# tokens of `../four.py`, or of 64, and the rest of the files are holes. PROGRAMS is the folder that `build.sh` filled,
# and what `four.py` needs of it comes along. FOLDER also gets `meminfo`, by which the store keeps 32 MiB of rows if
# slabs need 4 GiB: 8 GiB always stay free. See `../memory.cpp`.
set -e
programs=$1; folder=$2; tokens=${3:-64}
mkdir -p "$folder"
# Token i is 1000 + i, and 2 stands for those before the first one.
python3 - "$tokens" > "$folder/fours" <<'END'
import struct, sys
for i in range(int(sys.argv[1])):
    four = [1000 + i - back if back <= i else 2 for back in range(4)]
    sys.stdout.buffer.write(struct.pack('<4I', *four))
END
"$programs/files" make "$folder" 1 7
cp "$programs/files" "$programs"/lib{kernel,disk}.so "$folder/"
printf 'MemTotal: 125513728 kB\nMemFree: 12615680 kB\nMemAvailable: 12615680 kB\n' > "$folder/meminfo"
