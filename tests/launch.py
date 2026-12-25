#!/usr/bin/env python3
"""Tries `launch/start.sh` and `launch/stop.sh` on one Linux machine: four directories are the nodes, and small scripts the
engine and the mover. It needs neither a GPU nor SSH."""

import hashlib
import json
import os
import random
import re
import shutil
import signal
import struct
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

LAUNCH = Path(__file__).resolve().parent.parent / 'launch'
PORT = 18199

SSH = '''#!/bin/bash
# HOST COMMAND: the host is a directory.
export HOME="$NODES/$1" PATH="$NODES/bin:$PATH"
# A session may lock as much memory as the node's file `limit` says, until `sudo` has raised that for its shell.
ulimit() {
  [ "$*" = -l ] || return 1
  if [ -e "$HOME/raised.$$" ] || [ ! -e "$HOME/limit" ]; then echo unlimited; else cat "$HOME/limit"; fi
}
export -f ulimit
cd "$HOME" && exec bash -c "$2"
'''
# Says each line back. `slow` doesn't notice that the engine is gone, and `broken` ends at once.
MOVER = '''#!/usr/bin/env python3
import os, signal, sys, time
way = open(os.path.expanduser('~/way')).read().strip() if os.path.exists(os.path.expanduser('~/way')) else ''
print('mover: libraries at', os.environ.get('LD_LIBRARY_PATH'), file=sys.stderr, flush=True)
print('mover: given', *sys.argv[1:], os.environ.get('SPARKNET_ROCE_PROXY_CPU'), os.environ.get('SPARKNET_ROCE_QP_TIMEOUT'), file=sys.stderr, flush=True)
if way == 'broken': sys.exit(7)
for line in sys.stdin:
    if way == 'silent' and 'wait' in line: os.kill(os.getpid(), signal.SIGKILL)
    print('heard', line, end='', flush=True)
if way == 'slow': time.sleep(600)
'''
# Asks its mover something. Rank 0 serves HTTP then. It ends with 0 when its standard input does, and with 1 if the mover
# is gone.
ENGINE = '''#!/usr/bin/env python3
import http.server, os, signal, sys, threading, time
names = dict(zip(sys.argv[1::2], sys.argv[2::2]))
print('engine:', ' '.join(sys.argv[1:]), file=sys.stderr, flush=True)
orders, answers = os.fdopen(3, 'w'), os.fdopen(4)
def stops():
    sys.stdin.read()
    print('engine: told to stop', file=sys.stderr, flush=True)
    os._exit(0)
threading.Thread(target=stops, daemon=True).start()
print('hello', file=orders, flush=True)
said = answers.readline()
print('engine: the mover said', said.strip(), file=sys.stderr, flush=True)
if said != 'heard hello\\n': sys.exit(1)
class Says(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        ready = 503 if os.path.exists(os.path.expanduser('~/slow')) else 200
        self.send_response(ready if self.path == '/health_generate' else 404); self.end_headers()
    def log_message(self, *_): pass
if names['--rank'] == '0':
    if os.path.exists(os.path.expanduser('~/late')): time.sleep(4)
    http.server.ThreadingHTTPServer.allow_reuse_address = True
    server = http.server.ThreadingHTTPServer(('127.0.0.1', int(names['--port'])), Says)
    threading.Thread(target=server.serve_forever, daemon=True).start()
if os.path.exists(os.path.expanduser('~/way')): print('wait', file=orders, flush=True); answers.readline()
answers.readline()
print('engine: the mover is gone', file=sys.stderr, flush=True)
os._exit(1)
'''
# Raises the limit of a shell that `ssh` has started, or wants a password if the node has a file `password`.
SUDO = '''#!/bin/bash
if [ -e "$HOME/password" ]; then echo "sudo: a password is required" >&2; exit 1; fi
[[ "$*" =~ ^-n\\ prlimit\\ --memlock=unlimited:unlimited\\ --pid\\ ([0-9]+)$ ]] && grep -zqx -- -s "/proc/${BASH_REMATCH[1]}/cmdline" || exit 2
touch "$HOME/raised.${BASH_REMATCH[1]}"
'''
AWK = '''#!/bin/bash
# Says that little memory is free if the node has a file `low`.
if [ -e "$HOME/low" ]; then case "$*" in *MemAvailable*) echo 100; exit ;; esac; fi
exec /usr/bin/awk "$@"
'''


def runs(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(') ', 1)[1][0] != 'Z'
    except (FileNotFoundError, ProcessLookupError):
        return False


class Preview(unittest.TestCase):
    """No nodes or processes. Even an attempted connection fails this test."""
    pair = dict(DS41_RANKS='2', DS41_HOSTS='alpha beta', DS41_PEERS='10.0.0.1:29610,10.0.0.2:29610')

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.ssh = self.root / 'ssh'
        self.ssh.write_text('#!/bin/bash\ntouch "$TMPDIR/contacted"\nexit 79\n')
        self.ssh.chmod(0o755)

    def call(self, script, *args, status=0, **settings):
        env = dict(PATH=f"{self.root}:{os.environ['PATH']}", TMPDIR=str(self.root), DS41_SSH=str(self.ssh))
        done = subprocess.run(['bash', LAUNCH / script, *args], env={**env, **settings},
                              capture_output=True, text=True, timeout=10)
        said = done.stdout + done.stderr
        self.assertFalse((self.root / 'contacted').exists(), said)
        self.assertEqual(done.returncode, status, said)
        return said

    def test_four(self):
        for opts in ({}, {'DS41_RANKS': '4'}):
            said = self.call('start.sh', '--dry-run', **opts)
            self.assertEqual(said.count('--rank '), 4)
            self.assertNotIn('--ranks', said)
            self.assertNotIn('check its pack table', said)
            self.assertIn('ds41-pack-tp4/rank3.ds41', said)
            self.assertEqual(self.call('stop.sh', '--dry-run', **opts).count('would stop'), 4)

    def test_two(self):
        opts = ('--dry-run', '--config', LAUNCH / 'pair.conf.example')
        said = self.call('start.sh', *opts)
        self.assertIn('check its pack table against ~/models/ds41-pack-tp2/pack_manifest.json', said)
        lines = [line for line in said.splitlines() if line.startswith('rank ')]
        self.assertEqual(len(lines), 2)
        for i, line in enumerate(lines):
            self.assertIn(f'rank {i} (spark-0{i+1})', line)
            self.assertIn(f'--rank {i} --pack ~/models/ds41-pack-tp2/rank{i}.ds41', line)
            self.assertEqual(line.count('--ranks 2'), 1)
            self.assertIn('--leader 198.51.100.11:29610 ', line)
            self.assertIn('--map none ', line)
        self.assertEqual(self.call('stop.sh', *opts).count('would stop'), 2)
        said = self.call('start.sh', '--dry-run', DS41_PACK_DIR='/custom', **self.pair)
        self.assertIn('--pack /custom/rank1.ds41', said)
        cards = dict(self.pair, DS41_VERBS='nic-1:0,nic.2:0')
        self.assertIn('--card nic-1 --other-card nic.2 --gid 0', self.call('start.sh', '--dry-run', **cards))
        edge = dict(self.pair, DS41_PEERS='10.0.0.1:65371,10.0.0.2:65535')
        self.assertIn('--leader 10.0.0.1:65371', self.call('start.sh', '--dry-run', **edge))

    def test_refuse(self):
        for script in ('start.sh', 'stop.sh'):
            self.assertIn('only with --dry-run', self.call(script, status=1, **self.pair))
        for key, value, why in [
            ('DS41_RANKS', '4', 'name 4 nodes'), ('DS41_RANKS', '3', '2 or 4'),
            ('DS41_RANKS', '02', '2 or 4'), ('DS41_RANKS', '', '2 or 4'),
            ('DS41_HOSTS', 'a b c d', 'name 2 nodes'), ('DS41_HOSTS', 'a a', 'both on'),
            ('DS41_PEERS', '10.0.0.1:1', '2 addresses'), ('DS41_PEERS', '10.0.0.1:1,10.0.0.1:1', 'repeats'),
            ('DS41_PEERS', '10.0.0.1:1,10.0.0.2:1,', '2 addresses'),
            ('DS41_PEERS', '256.0.0.1:1,10.0.0.2:1', 'invalid address'),
            ('DS41_PEERS', '0.0.0.0:1,10.0.0.2:1', 'invalid address'),
            ('DS41_PEERS', '10.0.00.1:1,10.0.0.2:1', 'invalid address'),
            ('DS41_PEERS', '10.0.0.1:1,10.0.0.2:65536', 'invalid address'),
            ('DS41_PEERS', '10.0.0.1:65372,10.0.0.2:1', 'at most 65371'),
            ('DS41_SPARKNET_MAP', '/ring.json', 'requires four'),
            ('DS41_VERBS', 'a/b:0,c:0', 'DS41_VERBS has to be like'),
            ('DS41_VERBS', 'a:3,a:3', 'different cards'), ('DS41_VERBS', 'a:256,b:256', 'index from'),
            ('DS41_VERBS', 'a' * 64 + ':3,b:3', '63 bytes'),
        ]:
            with self.subTest(key=key, value=value):
                said = self.call('start.sh', '--dry-run', status=1, **{**self.pair, key: value})
                self.assertIn(why, said)
        self.assertIn('name 4 nodes', self.call('start.sh', '--dry-run', status=1, DS41_HOSTS='a b'))
        conf = self.root / 'invalid.conf'
        conf.write_text('DS41_RANKS=(2 4)\n')
        self.assertIn('single number', self.call('start.sh', '--dry-run', '--config', conf, status=1, **self.pair))


class Launch(unittest.TestCase):
    def setUp(self):
        self.nodes = Path(tempfile.mkdtemp(prefix='launch-'))
        self.addCleanup(shutil.rmtree, self.nodes, ignore_errors=True)
        self.addCleanup(self.kill_all)
        (self.nodes / 'bin').mkdir()
        self.write(self.nodes / 'ssh', SSH)
        self.write(self.nodes / 'bin' / 'awk', AWK)
        self.write(self.nodes / 'bin' / 'sudo', SUDO)
        for rank in range(4):
            home = self.home(rank)
            packs = home / 'models' / 'ds41-pack-tp4'
            packs.mkdir(parents=True)
            (home / 'ds41-run').mkdir()
            self.write(home / 'ds41-run' / 'engine', ENGINE)
            self.write(home / 'ds41-run' / 'mover', MOVER)
            for name in ('pack_manifest.json', 'tokenizer.json', 'engram_hash_meta_1214.bin'):
                (packs / name).write_text(name)
            for name in (f'rank{rank}.ds41', f'engram_L1_rank{rank}.bin', f'engram_L14_rank{rank}.bin'):
                (packs / name).write_text(f'{name} of this rank')
        self.settings = {
            'DS41_HOSTS': 'node0 node1 node2 node3', 'DS41_SSH': str(self.nodes / 'ssh'), 'DS41_PORT': str(PORT), 'NODES': str(self.nodes),
            'DS41_PEERS': '10.0.0.1:29610,10.0.0.2:29610,10.0.0.3:29610,10.0.0.4:29610', 'DS41_PREBOOT_COMPACT': '0',
            'DS41_STOP_TIMEOUT': '8', 'DS41_HEALTH_TIMEOUT': '40',
        }

    def write(self, path, text):
        path.write_text(text)
        path.chmod(0o755)

    def home(self, rank):
        return self.nodes / f'node{rank}'

    def run_dir(self, rank):
        return self.home(rank) / '.cache' / 'ds41-rattle'

    def call(self, script, *args, **settings):
        env = {k: v for k, v in os.environ.items() if not k.startswith('DS41_')}
        done = subprocess.run(['bash', LAUNCH / script, *args], env={**env, **self.settings, **settings}, capture_output=True, text=True, timeout=120)
        return done.returncode, done.stdout + done.stderr

    def start(self, *args, **settings):
        status, said = self.call('start.sh', *args, **settings)
        self.assertEqual(status, 0, said)
        return said

    def keeper(self, rank):
        return int((self.run_dir(rank) / f'rank{rank}.pid').read_text().split()[0])

    def family(self, pid):
        """The process and all that it has started."""
        below = subprocess.run(['pgrep', '-s', str(pid)], capture_output=True, text=True).stdout.split()
        return [int(one) for one in below]

    def child(self, rank, name):
        for pid in self.family(self.keeper(rank)):
            words = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
            if any(word.endswith(b'ds41-run/' + name.encode()) for word in words[:2]): return pid
        self.fail(f'rank {rank} has no {name}')

    def kill_all(self):
        for rank in range(4):
            if (self.run_dir(rank) / f'rank{rank}.pid').exists():
                for pid in self.family(self.keeper(rank)):
                    try: os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError: pass

    def log(self, rank):
        return (self.run_dir(rank) / f'rank{rank}.log').read_text()

    def says(self, rank, text):
        end = time.time() + 20
        while text not in self.log(rank) and time.time() < end: time.sleep(0.05)
        self.assertIn(text, self.log(rank))

    def ends(self, pid, seconds):
        end = time.time() + seconds
        while runs(pid) and time.time() < end: time.sleep(0.05)
        self.assertFalse(runs(pid), f'process {pid} still runs')

    def nothing_runs(self):
        for rank in range(4):
            self.assertFalse((self.run_dir(rank) / f'rank{rank}.pid').exists())
        mine = subprocess.run(['pgrep', '-f', str(self.nodes)], capture_output=True, text=True).stdout.split()
        self.assertEqual([pid for pid in mine if runs(pid) and int(pid) != os.getpid()], [])

    def test_sessions_that_may_lock_little_memory(self):
        for rank in 1, 3: (self.home(rank) / 'limit').write_text('8192\n')
        status, said = self.call('start.sh')
        self.assertEqual(status, 1)
        self.assertEqual(re.findall(r'^rank (\d) \(node\d\): FAIL a session of \S+ may lock only 8192 KiB .* DS41_RAISE_MEMLOCK=1 ', said, re.M), ['1', '3'], said)
        self.assertIn('nothing was started', said)
        self.nothing_runs()
        (self.home(3) / 'password').touch()
        status, said = self.call('start.sh', DS41_RAISE_MEMLOCK='1')
        self.assertEqual(status, 1)
        self.assertEqual(re.findall(r'^rank (\d) .*: FAIL .*: sudo: a password is required$', said, re.M), ['3'], said)
        self.nothing_runs()
        (self.home(3) / 'password').unlink()
        for old in self.home(1).glob('raised.*'): old.unlink()
        self.start(DS41_RAISE_MEMLOCK='1')
        # One session looks before the start, and another one starts the rank. Those that may lock all need no `sudo`.
        self.assertEqual([len(list(self.home(rank).glob('raised.*'))) for rank in range(4)], [0, 2, 0, 2])
        self.assertEqual(self.call('stop.sh')[0], 0)
        self.nothing_runs()

    def test_starts_and_stops(self):
        said = self.start('--max-slots', '32')
        self.assertIn('it answers', said)
        seen = []
        for rank in range(4):
            self.says(rank, 'the mover said')
            log = self.log(rank)
            self.says(rank, 'the mover said heard hello')
            self.assertIn('mover: libraries at /usr/local/cuda/lib64', log)
            packs = self.home(rank) / 'models/ds41-pack-tp4'
            self.assertIn(f'mover: given {packs}/engram_hash_meta_1214.bin {packs} fast 10\n', log)
            words = re.search(r'engine: (--rank .*)', log)[1].split()
            names = dict(zip(words[::2], words[1::2]))
            self.assertEqual(names.pop('--rank'), str(rank))
            self.assertEqual(names.pop('--pack'), str(self.home(rank) / f'models/ds41-pack-tp4/rank{rank}.ds41'))
            self.assertEqual(names.pop('--tokenizer'), str(self.home(rank) / 'models/ds41-pack-tp4/tokenizer.json'))
            self.assertEqual(names.pop('--map'), 'none')
            seen.append(names)
        self.assertTrue(all(names == seen[0] for names in seen))
        for name in ('--job', '--build', '--weights', '--table'):
            self.assertTrue(0 < int(seen[0][name]) < 2 ** 64)
        known = set(re.findall(r'\*b"(--[a-z-]+)"', (LAUNCH.parent / 'settings/src/lib.rt').read_text()))
        self.assertEqual(set(seen[0]) | {'--rank', '--pack', '--tokenizer', '--map'}, known - {'--ranks'})
        self.assertEqual((seen[0]['--slots'], seen[0]['--leader'], seen[0]['--gid']), ('32', '10.0.0.1:29610', '3'))
        status, said = self.call('start.sh')
        self.assertEqual(status, 1)
        self.assertEqual(said.count('this rank runs already'), 4)
        status, said = self.call('stop.sh', '--only', 'start-1')
        self.assertEqual((status, said.count('It stays')), (0, 4), said)
        keepers = [self.keeper(rank) for rank in range(4)]
        self.assertTrue(all(map(runs, keepers)))
        status, said = self.call('stop.sh')
        self.assertEqual((status, said.count('has ended')), (0, 4), said)
        self.assertNotIn('with an error', said)
        self.nothing_runs()
        for rank in range(4):
            self.assertIn('the mover ended with 0, the engine with 0', self.log(rank))
        status, said = self.call('stop.sh')
        self.assertEqual((status, said.count('nothing runs')), (0, 4), said)

    def test_cables(self):
        for rank in range(4):
            (self.home(rank) / 'ring.json').write_text('which card leads where')
            (self.home(rank) / 'ds41-run' / 'libsparknet_roce.so').write_text('a library')
        ring = {'DS41_SPARKNET_MAP': '~/ring.json', 'DS41_SPARKNET_PROXY_CPU': '7'}
        said = self.start(**ring)
        self.assertIn('by cables in a ring', said)
        for rank in range(4):
            self.says(rank, 'the mover said')
            home = self.home(rank)
            self.assertIn(f'mover: libraries at /usr/local/cuda/lib64:{home}/ds41-run', self.log(rank))
            self.assertRegex(self.log(rank), 'mover: given .* 7 10\n')
            self.assertIn(f'--map {home}/ring.json ', self.log(rank))
        self.assertEqual(self.call('stop.sh')[0], 0)
        (self.home(2) / 'ring.json').write_text('something else')
        status, said = self.call('start.sh', **ring)
        self.assertEqual(status, 1)
        self.assertRegex(said, "rank 2 .* isn't the same as elsewhere")
        (self.home(2) / 'ring.json').unlink()
        (self.home(1) / 'ds41-run' / 'libsparknet_roce.so').unlink()
        status, said = self.call('start.sh', **ring)
        self.assertEqual(status, 1)
        self.assertRegex(said, 'rank 2 .*ring.json is missing or empty')
        self.assertRegex(said, 'rank 1 .*has no libsparknet_roce.so')
        self.nothing_runs()

    def test_either_ends_with_the_other(self):
        self.start()
        self.says(1, 'the mover said'), self.says(2, 'the mover said')
        one, other = self.keeper(1), self.keeper(2)
        os.kill(self.child(1, 'mover'), signal.SIGKILL)
        self.ends(one, 15)
        self.assertIn('engine: the mover is gone', self.log(1))
        self.assertIn('the mover ended with 137, the engine with 1', self.log(1))
        os.kill(self.child(2, 'engine'), signal.SIGKILL)
        self.ends(other, 15)
        self.assertIn('the mover ended with 0, the engine with 137', self.log(2))
        status, said = self.call('stop.sh')
        self.assertEqual((status, said.count('had ended already'), said.count('has ended')), (0, 2, 2), said)
        wrong = [int(line.split()[1]) for line in said.splitlines() if ', with an error: see ' in line]
        self.assertEqual(wrong, [1, 2], said)
        self.nothing_runs()

    def test_a_mover_that_hangs_is_killed(self):
        (self.home(3) / 'way').write_text('slow')
        self.start(DS41_STOP_TIMEOUT='2')
        status, said = self.call('stop.sh')
        self.assertEqual(status, 0, said)
        self.assertRegex(self.log(3), 'keeper: process [0-9]+ is killed')
        self.nothing_runs()

    def test_passes_that_take_too_long(self):
        (self.home(0) / 'slow').touch()
        status, said = self.call('start.sh', DS41_HEALTH_TIMEOUT='12')
        self.assertEqual(status, 1)
        self.assertIn('it runs, but had no token within 10 seconds, for 12 seconds (HTTP 503)', said)
        self.assertIn('is stopped again', said)
        self.nothing_runs()

    def test_nothing_is_left_if_a_rank_fails(self):
        (self.home(0) / 'late').touch()
        for way in 'broken', 'silent':
            with self.subTest(way):
                (self.home(2) / 'way').write_text(way)
                status, said = self.call('start.sh')
                self.assertEqual(status, 1)
                self.assertRegex(said, 'rank 2 .*(ended|end)')
                self.assertIn('is stopped again', said)
                self.nothing_runs()

    def test_ranks_that_stop_each_other(self):
        # As in the engine, all ranks end when rank 0 does. So a keeper can be gone just before its signal.
        for i in range(int(os.environ.get('ROUNDS', 12))):
            with self.subTest(i):
                self.start()
                keepers = [self.keeper(rank) for rank in range(4)]
                others = [
                    subprocess.Popen(['bash', '-c', f'sleep 0.{random.randrange(1, 9)}; kill -TERM {keepers[rank]}'], stderr=subprocess.DEVNULL)
                    for rank in range(1, 4)
                ]
                status, said = self.call('stop.sh')
                for other in others: other.wait()
                self.assertEqual(status, 0, said)
                for rank in range(4):
                    self.assertIn('the mover ended with 0, the engine with 0', self.log(rank))
                self.nothing_runs()

    def test_low_memory_ends_a_rank(self):
        self.start()
        keeper = self.keeper(1)
        (self.home(1) / 'low').touch()
        self.ends(keeper, 25)
        self.assertIn('only 100 MiB of memory are free, and 3072 have to be', self.log(1))
        status, said = self.call('stop.sh')
        self.assertEqual(status, 0, said)
        status, said = self.call('start.sh')
        self.assertEqual(status, 1)
        self.assertIn('rank 1 (node1): FAIL only 100 MiB', said)
        self.nothing_runs()

    def test_pack_from_another_checkpoint(self):
        # Same index and tensor count on all ranks. Change one rank's data and its own checksum together.
        def pack(rank, value):
            header = struct.pack('<8sIIIIQQQQ32s24x', b'DS41PACK', 1, rank, 4, 0, 1, 112, 65536, 131072, index)
            digest = hashlib.sha256(value).digest()
            entry = struct.pack('<128sIIII4Q3Q32s', b'norm.weight', 1, 0, 1, 0, 5120, 0, 0, 0,
                                65536, len(value), len(value), digest)
            data = (header + entry).ljust(65536, b'\0') + value
            return data.ljust(131072, b'\0'), hashlib.sha256(header + entry).hexdigest()

        index = hashlib.sha256(b'same index').digest()
        folders = [self.home(i) / 'models' / 'ds41-pack-tp4' for i in range(4)]
        ranks = []
        for i, folder in enumerate(folders):
            data, table = pack(i, b'\x80\x3f' * 5120)
            (folder / f'rank{i}.ds41').write_bytes(data)
            ranks.append(dict(rank=i, num_tensors=1, total_file_bytes=len(data), table_sha256=table))
        hashes = ''.join(r['table_sha256'] for r in ranks)
        manifest = dict(format='ds41-pack-v1', world_size=4, checkpoint_index_sha256=index.hex(), ranks=ranks,
                        manifest_digest_u64='0x' + hashlib.sha256(hashes.encode()).hexdigest()[:16])
        for folder in folders:
            (folder / 'pack_manifest.json').write_text(json.dumps(manifest))
        path = folders[1] / 'rank1.ds41'
        correct = path.read_bytes()
        path.write_bytes(pack(1, b'\x00\x40' * 5120)[0])
        status, said = self.call('start.sh', '--check-packs')
        self.assertEqual(status, 1, said)
        self.assertRegex(said, 'rank 1 .*tensor table differs from the manifest')
        self.assertIn('nothing was started', said)
        self.nothing_runs()
        path.write_bytes(correct)
        # All tables now match. A different manifest on any node must still stop the start.
        other = folders[3] / 'pack_manifest.json'
        other.write_text(other.read_text() + '\n')
        status, said = self.call('start.sh', '--check-packs')
        self.assertEqual(status, 1, said)
        self.assertRegex(said, "rank 3 .*isn't the same as elsewhere")
        self.assertNotIn('cannot verify', said)
        self.nothing_runs()
        other.write_text(json.dumps(manifest))
        self.start('--check-packs')
        status, said = self.call('stop.sh')
        self.assertEqual(status, 0, said)
        self.nothing_runs()

    def test_nodes_have_to_be_alike(self):
        for name in 'ds41-run/engine', 'ds41-run/mover', 'models/ds41-pack-tp4/tokenizer.json', 'models/ds41-pack-tp4/engram_hash_meta_1214.bin':
            with self.subTest(name):
                path = self.home(3) / name
                before = path.read_text()
                path.write_text(before + '\n')
                status, said = self.call('start.sh')
                self.assertEqual(status, 1)
                self.assertRegex(said, "rank 3 .* isn't the same as elsewhere")
                self.assertIn('nothing was started', said)
                path.write_text(before)
        (self.home(1) / 'models/ds41-pack-tp4/engram_L14_rank1.bin').write_text('')
        status, said = self.call('start.sh')
        self.assertEqual(status, 1)
        self.assertIn('rank 1 (node1): FAIL', said)
        self.nothing_runs()

    def test_settings(self):
        conf = self.nodes / 'cluster.conf'
        for text, fault in {
            'DS41_MAX_SLOTS=65': 'DS41_MAX_SLOTS has to be from 1 to 64',
            'DS41_KV_TOKENS=1048575': 'DS41_MAX_MODEL_LEN is more than DS41_KV_TOKENS',
            'DS41_ENV=(DS41_SPEC_K=5)': "no setting 'DS41_ENV'",
            'DS41_PORT=$(id)': 'expected DS41_NAME=value',
            'DS41_PORT="`id`"': 'expected DS41_NAME=value',
            'DS41_PACK_DIR=~/packs': 'expected DS41_NAME=value, and a path with a ~ in quotes',
            'DS41_VERBS=one:3,other:2': 'the same index',
            'DS41_PEERS=10.0.0.1:1,10.0.0.2:1': 'has to have 4 addresses',
            'DS41_MIN_FREE_MIB=100': 'from 3072',
            'DS41_SPARKNET_MAP=ring.json': 'has to be a whole path',
            'DS41_SPARKNET_QP_TIMEOUT=32': 'from 1 to 31',
        }.items():
            with self.subTest(text):
                conf.write_text(f'# A comment\n\n{text}\n')
                name = text.split('=')[0]
                kept = self.settings.pop(name, None)
                status, said = self.call('start.sh', '--dry-run', '--config', str(conf))
                if kept is not None: self.settings[name] = kept
                self.assertNotEqual(status, 0)
                self.assertIn(fault, said)
        conf.write_text("DS41_HOSTS=(a b c d) # nodes\nDS41_PACK_DIR='~/my packs'\nDS41_PIN_CPU=7\n")
        del self.settings['DS41_HOSTS']
        status, said = self.call('start.sh', '--dry-run', '--config', str(conf), '--port', '8300')
        self.assertEqual(status, 0, said)
        self.assertIn('rank 3 (d): ~/ds41-run/engine --rank 3 --pack ~/my packs/rank3.ds41', said)
        self.assertEqual((said.count('--cpu 7'), said.count('--port 8300')), (4, 4))
        # Without a word about it, the mover's thread has the CPU that it has in ds41-fast.
        conf.write_text('DS41_HOSTS=(a b c d)\n')
        status, said = self.call('start.sh', '--dry-run', '--config', str(conf))
        self.assertEqual((status, said.count('--cpu 5')), (0, 4), said)


if __name__ == '__main__':
    unittest.main()
