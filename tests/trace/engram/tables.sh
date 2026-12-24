#!/bin/bash
# tables.sh PROGRAMS FOLDER: tables of the Engram for a mover that starts, but looks up no rows that anybody compares.
# Only the rows of a few tokens are there, and the rest of the files are holes. PROGRAMS is the folder that `build.sh`
# filled. FOLDER also gets `meminfo`, by which the store keeps 32 MiB of rows if slabs need 4 GiB: 8 GiB always stay
# free. See `../memory.cpp`.
set -e
programs=$1; folder=$2
mkdir -p "$folder"
python3 -c 'import struct, sys; sys.stdout.buffer.write(b"".join(struct.pack("<4I", n, 2, 2, 2) for n in range(64)))' \
    > "$folder/fours"
"$programs/files" make "$folder" 1 7
printf 'MemTotal: 125513728 kB\nMemFree: 12615680 kB\nMemAvailable: 12615680 kB\n' > "$folder/meminfo"
