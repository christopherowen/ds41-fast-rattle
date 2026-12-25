"""Check a rank against the common pack_manifest.json before starting any process.

ds41_pack.py hashes the header and the entries, including each tensor's checksum.
Padding and the payload are outside this hash. Keep the full checks after copying.
"""

import hashlib
import json
import os
import struct
import sys


def check(manifest, path, rank, world):
    with open(manifest, 'rb') as source:
        doc = json.load(source)
    if doc['format'] != 'ds41-pack-v1' or doc['world_size'] != world or not 0 <= rank < world:
        raise ValueError('wrong format, rank or number of ranks')
    ranks = doc['ranks']
    if len(ranks) != world or any(item['rank'] != i for i, item in enumerate(ranks)):
        raise ValueError('expected one entry per rank, in rank order')
    hashes = ''.join(item['table_sha256'] for item in ranks)
    if '0x' + hashlib.sha256(hashes.encode('ascii')).hexdigest()[:16] != doc['manifest_digest_u64']:
        raise ValueError('wrong manifest digest')

    expected = ranks[rank]
    with open(path, 'rb') as pack:
        header = pack.read(112)
        magic, version, owner, size, _, count, table, data, end, index = struct.unpack('<8sIIIIQQQQ32s24x', header)
        if (magic, version, owner, size) != (b'DS41PACK', 1, rank, world):
            raise ValueError('wrong pack format, rank or number of ranks')
        if (count != expected['num_tensors'] or end != expected['total_file_bytes']
                or end != os.fstat(pack.fileno()).st_size or index.hex() != doc['checkpoint_index_sha256']):
            raise ValueError('header differs from the manifest')
        left = count * 232
        if not 112 <= table <= table + left <= data <= end:
            raise ValueError('tensor table outside the pack')
        digest = hashlib.sha256(header)
        pack.seek(table)
        while left:
            chunk = pack.read(min(left, 1 << 20))
            if not chunk:
                raise ValueError('short tensor table')
            digest.update(chunk)
            left -= len(chunk)
    if digest.hexdigest() != expected['table_sha256']:
        raise ValueError('tensor table differs from the manifest')


if __name__ == '__main__':
    try:
        check(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    except (OSError, ValueError, KeyError, TypeError, struct.error) as error:
        sys.exit(f'cannot verify {sys.argv[2]} against {sys.argv[1]}: {error}')
