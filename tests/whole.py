#!/usr/bin/env python3
"""Starts the whole engine on one Linux machine with `launch/start.sh`, and is its client over HTTP.

    tests/whole.py ENGINE [NAME...]

ENGINE is the program for all four ranks. Four directories are the nodes, and a script takes the place of SSH. The
movers are the stand-ins of `tests/play`: four processes that compute a toy model and refuse any order that a mover
wouldn't take. It needs neither a GPU nor network cards.

What a client should get is computed apart: `tests/play/alone.cpp` runs the toy model one token at a time, and this
script writes the prompts, reads the tokens and cuts the text by itself. So nothing here asks the engine what is
right.

Environment: `SLOWER=5` gives everything five times as long, as an engine in QEMU's user mode needs it. `STAND_INS` is a
directory with `mover`, `alone` and `pictures`, if they are compiled already. Without the last one, or `cargo` to make it
of `pictures/`, the tests with images are left out. `REQUESTS=4000` is how many requests the test of the
memory sends. `STARVE=20,1000` lets rank 0 run for 20 ms and halts it for 1000, again and again, in the test in which
it gets hardly any CPU. `STRACE` is how to call strace, for the tests that hold rank 0 at one of its calls. Without
strace they are left out, and in QEMU they can't work. With `TALK=1` the test says when each request begins and ends, and
every four minutes where each of its own threads waits."""

import base64
import codecs
import contextlib
import faulthandler
import json
import os
import random
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAUNCH = HERE.parent / 'launch'
ENGINE = None
PORT, MEETING = 18299, 29710
# An emulated computer needs more time for everything: so many times as much.
SLOWER = int(os.environ.get('SLOWER', 1))
# So many arguments have the calls in the test with huge requests: about 15 bytes each.
HUGE = int(os.environ.get('HUGE', 600000 // SLOWER))
# The time for things that take a moment. The machine may be busy.
SOON = 60 * SLOWER
STRACE = os.environ.get('STRACE') or shutil.which('strace')

# `start.sh` wants every session to be allowed to lock all memory, for the network cards. Here are none.
SSH = '''#!/bin/bash
# HOST COMMAND: the host is a directory.
ulimit() { if [ "$*" = -l ]; then echo unlimited; else builtin ulimit "$@"; fi; }
export -f ulimit
export HOME="$NODES/$1"
cd "$HOME" && exec bash -c "$2"
'''
# What the launcher gives a mover comes after the ring. A node with a file `silent` has one that never answers. A file
# `last` says how many seconds it needs for the last order.
MOVER = '''#!/bin/bash
[ ! -e "$HOME/silent" ] || exec sleep 3600
[ ! -e "$HOME/last" ] || export LAST="$(< "$HOME/last")"
exec "$NODES/bin/mover" "$NODES/ring" "$@"
'''

# ---- The tokens of the toy

START, END, PAD, FIRST = 0, 1, 2, 3
# The marks have the numbers of DeepSeek's `tokenizer.json`. The vocabulary that is built into the engine has others for
# most of them. The file calls only these special.
MARKS = {
    '<｜begin▁of▁sentence｜>': START, '<｜end▁of▁sentence｜>': END, '<｜▁pad▁｜>': PAD,
    '<｜System｜>': 128799, '<｜User｜>': 128803, '<｜Assistant｜>': 128804, '<think>': 128821, '</think>': 128822,
    '｜DSML｜': 128825, '<｜deepseek_image｜>': 129264, '<｜/polygon｜>': 129271, '<｜polygon｜>': 129272,
    '<｜/point｜>': 129273, '<｜point｜>': 129274, '<｜/box｜>': 129275, '<｜box｜>': 129276, '<｜/ref｜>': 129277,
    '<｜ref｜>': 129278,
}
SPECIAL = {name for name, token in MARKS.items() if token <= PAD or token > 129264}
# Each byte is a token. Those that can be read come first, so a small toy says only these.
READABLE = [10, *range(32, 127)]
BYTES = READABLE + [byte for byte in range(256) if byte not in READABLE]
TOKEN_OF = {byte: FIRST + at for at, byte in enumerate(BYTES)}
# The toy says no marks but the first three, and that of an image if it is told to.
IMAGE = MARKS['<｜deepseek_image｜>']
SAYS = {**{MARKS[name]: name.encode() for name in [*list(MARKS)[:3], '<｜deepseek_image｜>']},
        **{token: bytes([byte]) for byte, token in TOKEN_OF.items()}}
FEW, ALL = FIRST + len(READABLE), FIRST + 256


def tokenizer(marks):
    """A `tokenizer.json` without merges. A byte is written as the letter that GPT-2 has for it."""
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    letters, more = {}, 0
    for byte in range(256):
        letters[byte] = chr(byte if byte in plain else 256 + more)
        more += byte not in plain
    vocab = {letters[byte]: token for byte, token in TOKEN_OF.items()}
    added = [{'id': token, 'content': name, 'special': name in SPECIAL} for name, token in marks.items()]
    return json.dumps({'version': '1.0', 'added_tokens': added, 'model': {'type': 'BPE', 'vocab': vocab, 'merges': []}})


def tokens_of(text):
    return [TOKEN_OF[byte] for byte in text.encode()]


def marked(marks, text):
    """The same, but the names of marks are the marks."""
    parts = re.split('(' + '|'.join(map(re.escape, marks)) + ')', text)
    return [token for part in parts for token in ([marks[part]] if part in marks else tokens_of(part))]


def text_of(tokens):
    """What the tokens say. Bytes that are no UTF-8 become U+FFFD, also if the text ends in the middle of a letter."""
    return codecs.decode(b''.join(SAYS[token] for token in tokens if token != END), 'utf-8', 'replace')


class Picture:
    """An image with noise, `high` and `wide` patches of 14 by 14 pixels. From 1510 patches on, and with 1024 rows at most,
    nobody makes it larger or smaller. `folder` gets its pixels for the toy, with no format around them. The file of a
    plain one is small: its lines are all the same."""

    def __init__(self, dice, folder, high, wide, plain=False):
        self.high, self.wide, self.rows = high, wide, (high + 2) // 3 * ((wide + 2) // 3 + 1) + 2
        assert high * wide >= 1510 and self.rows <= 1024
        line = 3 * 14 * wide
        pixels = dice.randbytes(line) * (14 * high) if plain else dice.randbytes(14 * high * line)
        self.file = Path(folder) / f'{dice.randrange(1 << 64):x}.rgb'
        self.file.write_bytes(pixels)
        # Each line has the number of its filter first, and 0 is none.
        lines = b''.join(b'\0' + pixels[at:at + line] for at in range(0, len(pixels), line))
        head = struct.pack('>IIBBBBB', 14 * wide, 14 * high, 8, 2, 0, 0, 0)
        self.png = b'\x89PNG\r\n\x1a\n' + b''.join(
            struct.pack('>I', len(data)) + name + data + struct.pack('>I', zlib.crc32(name + data))
            for name, data in ((b'IHDR', head), (b'IDAT', zlib.compress(lines, 1)), (b'IEND', b'')))

    def __str__(self):
        """As `alone` wants it."""
        return f'@{self.high},{self.wide},{self.file}'

    def block(self, kind):
        """As a request has it."""
        data = base64.b64encode(self.png).decode()
        if kind == 'message': return {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': data}}
        if kind == 'response': return {'type': 'input_image', 'image_url': f'data:image/png;base64,{data}'}
        return {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{data}'}}


def said_by(user):
    """The tokens of what a user says: a text, or a list of texts and pictures."""
    if isinstance(user, str): return tokens_of(user)
    out = []
    for at, block in enumerate(user):
        out += [*(tokens_of('\n\n') if at else []), *([block] if isinstance(block, Picture) else tokens_of(block))]
    return out


def content(kind, user):
    """The same as a request of this kind has it."""
    if isinstance(user, str): return user
    name = 'input_text' if kind == 'response' else 'text'
    return [block.block(kind) if isinstance(block, Picture) else {'type': name, 'text': block} for block in user]


def size_of(prompt):
    return sum(one.rows if isinstance(one, Picture) else 1 for one in prompt)


def talk(marks, messages, effort=None):
    """The prompt for a conversation of a system message and turns of a user and the model. If the user says two things in
    a row, they are one message, with an empty line between them."""
    out = [START]
    if effort is not None or messages[0][0] == 'system': out.append(marks['<｜System｜>'])
    if effort is not None:
        out += tokens_of(f'Reasoning Effort: {effort} (range 1-100, the higher the value, the more thorough the '
                         'reasoning)\n\n')
    for at, (role, text) in enumerate(messages):
        last = at == len(messages) - 1
        if role == 'user':
            goes_on = at > 0 and messages[at - 1][0] == 'user'
            out += [*(tokens_of('\n\n') if goes_on else [marks['<｜User｜>']]), *said_by(text)]
            if last or messages[at + 1][0] != 'user':
                out += [marks['<｜Assistant｜>'], marks['<think>' if effort is not None and last else '</think>']]
        if role == 'assistant': out += [*tokens_of(text), END]
        if role == 'system': out += tokens_of(text)
    return out


# What a prompt says about tools, from `render_tools` of ds41-fast.
TOOLS = '''

## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a \
"<｜DSML｜ calls>" block like the following:

<｜DSML｜ calls>
<｜DSML｜ invoke name="$TOOL_NAME">
<｜DSML｜ parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜ parameter>
...
</｜DSML｜ invoke>
<｜DSML｜ invoke name="$TOOL_NAME2">
...
</｜DSML｜ invoke>
</｜DSML｜ calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, \
objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> \
BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

%s

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
'''


def told_form(schema):
    """What a prompt says about the form of the answer."""
    return ('\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n'
            + json.dumps(schema, separators=(',', ':'), ensure_ascii=False))


def follows(value, schema):
    """Whether a value is one that the schema allows, for the few kinds of schemas here."""
    if 'enum' in schema: return any(type(value) is type(one) and value == one for one in schema['enum'])
    kind = schema.get('type')
    if kind == 'object':
        parts = schema.get('properties', {})
        return (isinstance(value, dict) and all(name in value for name in schema.get('required', []))
                and all(follows(one, parts[name]) if name in parts else schema.get('additionalProperties', True)
                        for name, one in value.items()))
    if kind == 'array':
        return (isinstance(value, list) and schema.get('minItems', 0) <= len(value) <= schema.get('maxItems', 1 << 30)
                and all(follows(one, schema.get('items', {})) for one in value))
    if kind == 'string': return isinstance(value, str) and len(value) <= schema.get('maxLength', 1 << 30)
    if kind == 'integer': return isinstance(value, int) and not isinstance(value, bool)
    return kind is None or kind == 'boolean' and isinstance(value, bool)


def some_schema(dice, depth=2):
    """A schema whose texts end soon, whatever the toy says."""
    kind = dice.choice(['enum', 'boolean', 'string'] + ['object', 'object', 'array'] * (depth > 0))
    if kind == 'enum': return {'enum': dice.sample(['yes', 'no', 'über', 7, 77, None, True, 'yes, "but"'], dice.randint(1, 5))}
    if kind == 'boolean': return {'type': 'boolean'}
    if kind == 'string': return {'type': 'string', 'maxLength': dice.randint(0, 9)}
    if kind == 'array':
        least = dice.randint(0, 2)
        return {'type': 'array', 'items': some_schema(dice, depth - 1), 'minItems': least, 'maxItems': least + dice.randint(0, 3)}
    names = dice.sample(['a', 'name', 'naïve', 'x y', 'names'], dice.randint(1, 4))
    return {'type': 'object', 'properties': {name: some_schema(dice, depth - 1) for name in names},
            'required': [name for name in names if dice.random() < 0.7], 'additionalProperties': False}


class Model:
    """The toy model, one token at a time."""

    def __init__(self, program, words):
        self.words, self.lock = words, threading.Lock()
        self.process = subprocess.Popen([program], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def close(self):
        self.process.stdin.close()
        self.process.stdout.close()
        self.process.wait()

    def says(self, prompt, most, seed=0, temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, stop=END, told=None):
        """The tokens that a request gets, with the one that ends them. If the toy is `told` what to say, then the
        numbers that make it do so."""
        heat, top_p, min_p = [struct.unpack('<I', struct.pack('<f', one))[0] for one in (temperature, top_p, min_p)]
        line = [self.words, most, stop, seed & 0xffffffff, seed >> 32, heat, top_p, top_k, min_p, *prompt]
        if told: line += [':', *told]
        with self.lock:
            print(*line, file=self.process.stdin, flush=True)
            return [int(one) for one in self.process.stdout.readline().split()]


class Wanted:
    """What a client should get: the text, why it ends, and how many tokens it took."""

    def __init__(self, tokens, most, stops=()):
        self.why = 'stop' if tokens[-1] == END else 'length'
        self.tokens, self.text, self.stop = tokens, text_of(tokens), None
        for count in range(1, len(tokens) + 1) if stops else ():
            # A stop text counts from the token on that ends it.
            text = text_of(tokens[:count])
            found = [(text.find(stop), stop) for stop in stops if stop in text]
            if found:
                at, self.stop = min(found)
                self.tokens, self.text, self.why = tokens[:count], text[:at], 'stop'
                break


# ---- The client

class Answer:
    """A connection to the server, and what came back."""

    def __init__(self, path, body=None, port=PORT, limit=SOON, method=None):
        self.socket = socket.create_connection(('127.0.0.1', port), timeout=limit)
        data = b'' if body is None else json.dumps(body).encode()
        self.method = method = method or ('GET' if body is None else 'POST')
        head = f'{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: {len(data)}\r\n'
        self.socket.sendall((head + 'Content-Type: application/json\r\n\r\n').encode() + data)
        self.bytes, self.status, self.head = b'', None, None

    def more(self):
        """Some more bytes. False after the last ones."""
        part = self.socket.recv(65536)
        self.bytes += part
        if self.status is None and b'\r\n\r\n' in self.bytes:
            head, self.bytes = self.bytes.split(b'\r\n\r\n', 1)
            lines = head.decode().split('\r\n')
            self.status = int(lines[0].split()[1])
            self.head = {name.lower(): value.strip() for name, value in (line.split(':', 1) for line in lines[1:])}
        return bool(part)

    def whole(self):
        while self.more(): pass
        self.socket.close()
        length = (self.head or {}).get('content-length')
        if self.method == 'HEAD':
            if self.bytes: raise AssertionError('an answer to HEAD has a body')
        elif length is not None and int(length) != len(self.bytes): raise AssertionError('the answer is not whole')
        return self

    def until(self, count):
        """Waits for so many events."""
        while self.bytes.count(b'\n\n') < count:
            if not self.more(): return self
        return self

    def json(self):
        return json.loads(self.whole().bytes)

    def events(self):
        """The events of a stream, as (name, data). What comes after the last one has to be nothing."""
        *all_of, rest = self.bytes.decode().split('\n\n')
        if rest: raise AssertionError(f'the stream ends in the middle of an event: {rest!r}')
        found = []
        for one in all_of:
            fields = [line.split(': ', 1) for line in one.split('\n') if not line.startswith(':')]
            if not fields: continue
            fields = dict(fields)
            data = fields['data']
            found.append((fields.get('event'), data if data == '[DONE]' else json.loads(data)))
        return found

    def leave(self):
        """Closes at once, without reading the rest."""
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack('ii', 1, 0))
        self.socket.close()


class Stream(threading.Thread):
    """A client that gets tokens all the time, and notes when."""

    def __init__(self):
        super().__init__(daemon=True)
        body = {'messages': [{'role': 'user', 'content': 'Go on.'}], 'stream': True, 'max_tokens': 90000,
                'ignore_eos': True}
        self.answer, self.at, self.over = Answer('/v1/chat/completions', body), [], False

    def run(self):
        while not self.over and self.answer.more():
            self.at.append(time.monotonic())
            self.answer.bytes = b''
        self.answer.leave()

    def gap(self, start, end):
        """The largest one that lies between two times, at least in part, in milliseconds."""
        at = [one for one in list(self.at) if one >= start - 1]
        pairs = [(one, other) for one, other in zip(at, at[1:]) if other > start and one < end]
        return max((other - one for one, other in pairs), default=float('nan')) * 1e3


def runs(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(') ', 1)[1][0] != 'Z'
    except (FileNotFoundError, ProcessLookupError):
        return False


class Whole(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if 'STAND_INS' in os.environ:
            cls.built = Path(os.environ['STAND_INS']).resolve()
            return
        cls.built = Path(tempfile.mkdtemp(prefix='whole-'))
        cls.addClassCleanup(shutil.rmtree, cls.built, ignore_errors=True)
        if shutil.which('cargo'):
            made = cls.built / 'target'
            subprocess.run(['cargo', 'build', '--release', '--offline', '--quiet', '--target-dir', made, '--manifest-path',
                            HERE.parent / 'pictures' / 'Cargo.toml'], check=True)
            shutil.copy(made / 'release' / 'pictures', cls.built / 'pictures')
        for name, source in ('mover', 'process'), ('alone', 'alone'):
            subprocess.run(['g++', '-std=c++17', '-O2', HERE / 'play' / f'{source}.cpp', '-o', cls.built / name],
                           check=True)

    def setUp(self):
        self.nodes = Path(tempfile.mkdtemp(prefix='whole-'))
        self.addCleanup(shutil.rmtree, self.nodes, ignore_errors=True)
        self.addCleanup(self.kill_all)
        (self.nodes / 'bin').mkdir()
        shutil.copy(self.built / 'mover', self.nodes / 'bin' / 'mover')
        self.write(self.nodes / 'ssh', SSH)
        for rank in range(4):
            packs = self.home(rank) / 'models' / 'ds41-pack-tp4'
            packs.mkdir(parents=True)
            (self.home(rank) / 'ds41-run').mkdir()
            shutil.copy(ENGINE, self.home(rank) / 'ds41-run' / 'engine')
            (self.home(rank) / 'ds41-run' / 'engine').chmod(0o755)
            self.write(self.home(rank) / 'ds41-run' / 'mover', MOVER)
            for name in ('pack_manifest.json', 'engram_hash_meta_1214.bin'): (packs / name).write_text(name)
            for name in (f'engram_L1_rank{rank}.bin', f'engram_L14_rank{rank}.bin'): (packs / name).write_text(name)
        self.give(MARKS)
        # The nodes are one machine, so each rank needs an address of its own only in the list.
        self.settings = {
            'DS41_HOSTS': 'node0 node1 node2 node3', 'DS41_SSH': str(self.nodes / 'ssh'), 'NODES': str(self.nodes),
            'DS41_PEERS': ','.join([f'127.0.0.1:{MEETING}'] * 4), 'DS41_PORT': str(PORT), 'DS41_PREBOOT_COMPACT': '0',
            'DS41_MAX_SLOTS': '6', 'DS41_KV_TOKENS': '400000', 'DS41_MAX_MODEL_LEN': '100000',
            'DS41_KV_FLOOR_MIB': '3072', 'DS41_STOP_TIMEOUT': str(20 * SLOWER),
            'DS41_HEALTH_TIMEOUT': str(180 * SLOWER),
        }
        self.model = self.album = None

    # ---- The nodes

    def write(self, path, text):
        path.write_text(text)
        path.chmod(0o755)

    def home(self, rank):
        return self.nodes / f'node{rank}'

    def run_dir(self, rank):
        return self.home(rank) / '.cache' / 'ds41-rattle'

    def log(self, rank):
        path = self.run_dir(rank) / f'rank{rank}.log'
        return path.read_text(errors='replace') if path.exists() else ''

    def logs(self):
        return ''.join(f'\n---- rank {rank}\n{self.log(rank)[-3000:]}' for rank in range(4))

    def call(self, script, *args, limit=600 * SLOWER, **settings):
        env = {name: value for name, value in os.environ.items() if not name.startswith('DS41_')}
        done = subprocess.run(['bash', LAUNCH / script, *args], env={**env, **self.settings, **settings},
                              capture_output=True, text=True, timeout=limit)
        return done.returncode, done.stdout + done.stderr

    def shifted(self):
        """The marks have neither the numbers of DeepSeek's file nor the built-in ones. The engine has 0 and 1 for the
        start and the end of a text and 129264 for a part of an image as constants, as ds41-fast does."""
        fixed = (START, END, PAD, 129264)
        self.give({name: token if token in fixed else token + (7 if token < 129000 else 1)
                   for name, token in MARKS.items()})

    def give(self, marks):
        """All ranks get a vocabulary with these marks."""
        self.marks = marks
        for rank in range(4):
            (self.home(rank) / 'models' / 'ds41-pack-tp4' / 'tokenizer.json').write_text(tokenizer(marks))

    def sees(self, rows):
        """From the next start on the pack has the image model, with memory for so many rows of pictures."""
        if not (self.built / 'pictures').exists(): self.skipTest('there is no program `pictures`')
        self.album = rows
        shutil.copy(self.built / 'pictures', self.home(0) / 'ds41-run' / 'pictures')

    def picture(self, dice, high=39, wide=42, plain=False):
        return Picture(dice, self.nodes, high, wide, plain)

    def start(self, words=FEW, bad=0, right=75, missing=5, manner=0, told=(), **settings):
        """All ranks run, with a toy that has so many tokens. One row in `bad` has no numbers. Of 100 drafts so many are
        right and so many are missing, and `manner` is how the drafter says how sure it is (see `tests/play/mover.hpp`).
        `told` has pairs of a prompt and what the toy says after it."""
        self.model = Model(self.built / 'alone', words)
        self.addCleanup(self.model.close)
        # Each answer is a line of sums and tokens.
        numbers = [self.model.says(prompt, 0, told=tokens) for prompt, tokens in told]
        says = ''.join(' '.join(map(str, line)) + '\n' for line in numbers)
        # `start.sh` looks for this name in a pack.
        album, sees = ('', '') if self.album is None else (f' 0 {self.album}', 'vision.norm.weight\n')
        for rank in range(4):
            (self.home(rank) / 'models' / 'ds41-pack-tp4' / f'rank{rank}.ds41').write_text(
                f'toy {words} 639 4294967295 {bad} 1 {right} {missing} {manner}{album}\n{says}{sees}')
        status, said = self.call('start.sh', **settings)
        self.assertEqual(status, 0, said + self.logs())
        self.assertIn('it answers', said)
        return said

    def keeper(self, rank):
        return int((self.run_dir(rank) / f'rank{rank}.pid').read_text().split()[0])

    def family(self, pid):
        """The process and all that it has started."""
        below = subprocess.run(['pgrep', '-s', str(pid)], capture_output=True, text=True).stdout.split()
        return [int(one) for one in below]

    def child(self, rank, name):
        """The engine or the mover of a rank, or the program that reads images."""
        path = {'mover': 'bin/mover'}.get(name, f'node{rank}/ds41-run/{name}')
        for pid in self.family(self.keeper(rank)):
            with contextlib.suppress(FileNotFoundError):
                first = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')[0]
                if first == str(self.nodes / path).encode(): return pid
        self.fail(f'rank {rank} has no {name}')

    def kill_all(self):
        for rank in range(4):
            if (self.run_dir(rank) / f'rank{rank}.pid').exists():
                for pid in self.family(self.keeper(rank)):
                    with contextlib.suppress(ProcessLookupError): os.kill(pid, signal.SIGKILL)

    def ends(self, pid, seconds):
        end = time.time() + seconds * SLOWER
        while runs(pid) and time.time() < end: time.sleep(0.05)
        self.assertFalse(runs(pid), f'process {pid} still runs' + self.logs())

    def nothing_runs(self):
        for rank in range(4): self.assertFalse((self.run_dir(rank) / f'rank{rank}.pid').exists())
        mine = subprocess.run(['pgrep', '-f', str(self.nodes)], capture_output=True, text=True).stdout.split()
        self.assertEqual([pid for pid in mine if runs(pid) and int(pid) != os.getpid()], [])

    def stop(self):
        """All eight processes end well, and nothing is left over."""
        status, said = self.call('stop.sh')
        # Rank 0 stops the others too, so one may have ended before its own signal. None has to be killed.
        ends = said.count('has ended') + said.count('had ended already')
        self.assertEqual((status, ends), (0, 4), said + self.logs())
        self.assertNotIn('with an error', said, self.logs())
        for rank in range(4): self.assertIn('the mover ended with 0, the engine with 0', self.log(rank), self.logs())
        self.nothing_runs()

    # ---- Rank 0, held at one of its calls

    def hold(self, *holds, others=(), shows=0):
        """From the next start on, strace writes down the calls of rank 0 and holds some of them: `holds` says which, as
        its `inject` does. `others` is the same for the other ranks. Of lists and texts it writes `shows` items."""
        for rank in range(4):
            here = self.home(rank) / 'ds41-run'
            if not (here / 'held').exists(): (here / 'engine').rename(here / 'held')
            # `start.sh` wants the same engine on all ranks, so what differs is in a file of its own.
            (here / 'holds').write_text(' '.join(f'-e inject={one}' for one in (others if rank else holds)))
            # With -D the engine keeps its process and strace is another one, so signals go to the engine.
            self.write(here / 'engine', '#!/bin/bash\n'
                f'here=$(dirname "$0")\nexec {STRACE} -D -s {shows} $(< "$here/holds") -o "$here/calls" --argv0="$0" '
                '-e trace=write,ppoll,getrandom,sendto,recvfrom,exit_group "$here/held" "$@"\n')

    def calls(self, rank=0):
        """The calls of a rank since its start, without the end that strace gives a line on."""
        lines = (self.home(rank) / 'ds41-run' / 'calls').read_text(errors='replace').splitlines()
        return [line for line in lines if '(' in line]

    # ---- The three interfaces, whole and as streams

    def check(self, answer, want, prompt, kind, streams, thinks=False, cached=None):
        """Compares an answer with what it should be. `cached` is how many tokens may have been there, at least."""
        if answer.status is None:
            # The engine is gone. The keepers soon write how it ended.
            time.sleep(5 * SLOWER)
            self.fail(self.logs())
        self.assertEqual(answer.status, 200, answer.bytes)
        text, thought, why, usage = getattr(self, f'{kind}_{"stream" if streams else "whole"}')(answer)
        # As in ds41-fast, a chat's thought comes without the line feeds before it.
        said = want.text.lstrip('\n') if kind != 'text' and thinks else want.text
        self.assertEqual((text, thought), ('', said) if thinks else (said, ''))
        self.assertEqual(why, want.why)
        self.assertEqual((usage['prompt'], usage['written']), (size_of(prompt), len(want.tokens)))
        self.assertLessEqual(usage['cached'], size_of(prompt))
        if cached is not None: self.assertGreaterEqual(usage['cached'], cached)
        return usage

    @staticmethod
    def open_usage(usage):
        assert usage['total_tokens'] == usage['prompt_tokens'] + usage['completion_tokens']
        return {'prompt': usage['prompt_tokens'], 'written': usage['completion_tokens'],
                'cached': usage['prompt_tokens_details']['cached_tokens']}

    def text_whole(self, answer):
        body = json.loads(answer.bytes)
        self.assertEqual(body['object'], 'text_completion')
        [choice] = body['choices']
        return choice['text'], '', choice['finish_reason'], self.open_usage(body['usage'])

    def text_stream(self, answer):
        events = [data for _, data in answer.events()]
        self.assertEqual(events.pop(), '[DONE]')
        usage = events.pop()
        self.assertEqual(usage['choices'], [])
        whys = [event['choices'][0]['finish_reason'] for event in events]
        self.assertEqual([why for why in whys[:-1] if why is not None], [])
        return ''.join(event['choices'][0]['text'] for event in events), '', whys[-1], self.open_usage(usage['usage'])

    def chat_whole(self, answer):
        body = json.loads(answer.bytes)
        self.assertEqual(body['object'], 'chat.completion')
        [choice] = body['choices']
        said = choice['message']
        self.assertEqual(said['role'], 'assistant')
        return (said.get('content') or '', said.get('reasoning_content') or '', choice['finish_reason'],
                self.open_usage(body['usage']))

    def chat_stream(self, answer):
        events = [data for _, data in answer.events()]
        self.assertEqual(events.pop(), '[DONE]')
        usage = [event['usage'] for event in events if event.get('usage')]
        self.assertEqual(len(usage), 1, events[-2:])
        choices = [event['choices'][0] for event in events if event['choices']]
        whys = [choice['finish_reason'] for choice in choices]
        self.assertEqual([why for why in whys[:-1] if why is not None], [])
        both = [''.join(choice['delta'].get(name) or '' for choice in choices)
                for name in ('content', 'reasoning_content')]
        return *both, whys[-1], self.open_usage(usage[0])

    def message_usage(self, usage):
        cached = usage['cache_read_input_tokens']
        self.assertEqual(usage['cache_creation_input_tokens'], 0)
        return {'prompt': usage['input_tokens'] + cached, 'written': usage['output_tokens'], 'cached': cached}

    WHY = {'end_turn': 'stop', 'stop_sequence': 'stop', 'max_tokens': 'length'}

    def message_whole(self, answer):
        body = json.loads(answer.bytes)
        self.assertEqual((body['type'], body['role']), ('message', 'assistant'))
        said = {'text': '', 'thinking': ''}
        for block in body['content']: said[block['type']] += block[block['type']]
        return said['text'], said['thinking'], self.WHY[body['stop_reason']], self.message_usage(body['usage'])

    def message_stream(self, answer):
        events = [(name, data) for name, data in answer.events() if name != 'ping']
        for name, data in events: self.assertEqual(name, data['type'])
        names = [name for name, _ in events]
        self.assertEqual((names[0], names[-2:]), ('message_start', ['message_delta', 'message_stop']))
        said, open_one = {'text': '', 'thinking': ''}, None
        for name, data in events[1:-2]:
            if name == 'content_block_start':
                self.assertIsNone(open_one)
                open_one = (data['index'], data['content_block']['type'])
            elif name == 'content_block_delta':
                self.assertEqual(data['index'], open_one[0])
                said[open_one[1]] += data['delta'][open_one[1]]
            else:
                self.assertEqual((name, data['index']), ('content_block_stop', open_one[0]))
                open_one = None
        self.assertIsNone(open_one)
        end = events[-2][1]
        usage = {**events[0][1]['message']['usage'], **end['usage']}
        return said['text'], said['thinking'], self.WHY[end['delta']['stop_reason']], self.message_usage(usage)

    def request(self, dice, kind, streams, prompt=None, most=None, stops=(), thinks=False, sampled=None):
        """A path, a body, the prompt's tokens, and what should come of it."""
        most = most or dice.choice([1, 2, 7, 40, 120, 300])
        sampled = dice.random() < 0.5 if sampled is None else sampled
        sample = {'seed': dice.randrange(1 << 53), 'temperature': 0.0}
        if sampled:
            sample['temperature'] = dice.choice([0.25, 0.5, 1.0])
            for name, some in ('top_p', [0.1, 0.9, 1]), ('top_k', [0, 1, 40, -1]), ('min_p', [0, 0.05, 1]):
                if dice.random() < 0.3: sample[name] = dice.choice(some)
        prompt = prompt if prompt is not None else words(dice, dice.choice([1, 5, 40, 200, 1500, 6000]))
        body = {'model': 'toy', 'max_tokens': most, 'stream': streams, **sample}
        if kind == 'text':
            if isinstance(prompt, str): body['add_special_tokens'] = True
            tokens = [START, *tokens_of(prompt)] if isinstance(prompt, str) else prompt
            body['prompt'], path = prompt, '/v1/completions'
            if stops: body['stop'] = list(stops)
            if streams: body['stream_options'] = {'include_usage': True}
        else:
            turns = [('user', prompt)] if isinstance(prompt, str) else prompt
            tokens = talk(self.marks, turns, 75 if thinks else None)
            system = [text for role, text in turns if role == 'system']
            said = [{'role': role, 'content': content(kind, text)} for role, text in turns if role != 'system']
            if kind == 'chat':
                body['messages'] = [{'role': 'system', 'content': text} for text in system] + said
                body['reasoning_effort'], path = 'high' if thinks else 'none', '/v1/chat/completions'
                if stops: body['stop'] = list(stops)
                if streams: body['stream_options'] = {'include_usage': True}
            else:
                body['messages'], path = said, '/v1/messages'
                if system: body['system'] = system[0]
                if thinks: body['thinking'] = {'type': 'enabled', 'budget_tokens': 9000}
                if stops: body['stop_sequences'] = list(stops)
        # Without noise there is nothing to choose among, and the likeliest token alone is what comes then.
        heat = 0.0 if sample.get('top_k') == 1 else sample['temperature']
        filters = {'top_p': sample.get('top_p', 1), 'top_k': max(0, sample.get('top_k', 0)), 'min_p': sample.get('min_p', 0)}
        want = Wanted(self.model.says(tokens, most, sample['seed'], heat, **filters), most, stops)
        return path, body, tokens, want

    def ask(self, dice, kind, streams, cached=None, **how):
        path, body, tokens, want = self.request(dice, kind, streams, **how)
        return self.check(Answer(path, body).whole(), want, tokens, kind, streams, how.get('thinks', False), cached)

    def works(self):
        """It still answers as it should."""
        self.ask(random.Random(time.time_ns()), 'text', False, prompt='does it still work?', most=20)

    def numbers(self):
        """What `/metrics` says."""
        text, found = Answer('/metrics').whole().bytes.decode(), {}
        for line in text.splitlines():
            if line and not line.startswith('#'):
                name, value = line.rsplit(' ', 1)
                found[name] = float(value)
        return found

    # ---- The tests

    def test_a_start_a_stream_and_a_stop(self):
        """The least that has to work, and how long each step took. On a slow computer this comes first."""
        def at(what): print(f'{what} at {time.monotonic() - began:.0f} s', file=sys.stderr, flush=True)
        began = time.monotonic()
        self.start()
        at('it runs')
        self.ask(random.Random(11), 'text', True, prompt='one stream', most=40)
        at('the stream was right')
        self.stop()
        at('it has stopped')
        print(self.logs(), file=sys.stderr, flush=True)

    def test_the_sizes_of_the_launcher(self):
        """The other tests have few slots and little memory, so that both run out. Here `start.sh` chooses, with 52 times as
        much memory, and a long prompt needs several slabs of it at once."""
        for name in 'MAX_SLOTS', 'KV_TOKENS', 'MAX_MODEL_LEN', 'KV_FLOOR_MIB': del self.settings[f'DS41_{name}']
        self.start()
        self.ask(random.Random(12), 'text', True, prompt='one stream', most=40)
        self.ask(random.Random(13), 'text', True, prompt='a long text ' * 10000, most=40)
        self.stop()

    @unittest.skipIf(SLOWER > 1, 'the engine has its times in seconds, and an emulated one needs more')
    def test_a_slow_last_order(self):
        """The mover of one rank needs long for the last order, in which a real one closes its network cards. All ends well
        if there is time for it. If there isn't, the client is gone long before, rank 0 says who was late and at what, and
        nothing runs any more."""
        # As it is if nobody sets it.
        self.settings['DS41_STOP_TIMEOUT'] = '10'
        for rank in 0, 2:
            last = self.home(rank) / 'last'
            for seconds in 0, 6:
                last.write_text(f'{seconds}')
                self.start()
                self.works()
                self.stop()
            last.write_text('60')
            self.start()
            path, body, _, _ = self.request(random.Random(2), 'text', True, prompt='one', most=30, sampled=False)
            answer = Answer(path, {**body, 'max_tokens': 90000, 'ignore_eos': True})
            answer.until(1)
            began, gone = time.monotonic(), []
            thread = threading.Thread(target=lambda: (answer.whole(), gone.append(time.monotonic() - began)))
            thread.start()
            status, said = self.call('stop.sh')
            took = time.monotonic() - began
            thread.join()
            print(f'rank {rank}: the client was gone after {gone} s, and all ranks after {took:.1f} s', file=sys.stderr)
            self.assertIn(b'event: error', answer.bytes)
            self.assertLess(gone[0], 10, self.logs())
            self.assertEqual((status, said.count('has ended')), (0, 4), said + self.logs())
            # Rank 0 is the one that says so, and it ends with an error too.
            wrong = [int(line.split()[1]) for line in said.splitlines() if 'has ended, with an error: see ' in line]
            self.assertEqual(wrong, sorted({0, rank}), said + self.logs())
            seconds = '1[01]' if rank == 0 else '[89]'
            self.assertRegex(self.log(0), f"rank {rank} doesn't answer\nengine: it had {seconds} s to close its network ")
            self.nothing_runs()
            last.unlink()

    def test_pages(self):
        self.start()
        self.assertEqual(Answer('/health_generate').whole().status, 200)
        self.assertEqual(Answer('/health').whole().status, 200)
        models = Answer('/v1/models').json()
        self.assertEqual(models['object'], 'list')
        self.assertTrue(models['data'][0]['id'])
        self.assertEqual(Answer('/nowhere').whole().status, 404)
        # Where the two interfaces have nothing, their clients get JSON.
        for path, kind in ('/v1/nowhere', 'invalid_request_error'), ('/v1/messages/nowhere', 'not_found_error'):
            nowhere = Answer(path).whole()
            self.assertEqual((nowhere.status, json.loads(nowhere.bytes)['error']['type']), (404, kind))
        for path in '/health', '/v1/models', '/v1/nowhere': self.assertEqual(Answer(path, method='HEAD').whole().status, 404)
        # A chat's stream says what it used only if it is asked to.
        chat = {'messages': [{'role': 'user', 'content': 'a'}], 'stream': True, 'max_tokens': 3}
        events = Answer('/v1/chat/completions', chat).whole().events()
        self.assertFalse([data for _, data in events if data != '[DONE]' and data.get('usage')])
        self.stop()

    def test_numbers(self):
        self.start()
        before = self.numbers()
        self.assertTrue(before, 'there is nothing in /metrics')
        self.assertEqual((before['ds41_slots_total'], before['ds41_active_slots']), (6, 0))
        path, body, tokens, want = self.request(random.Random(0), 'text', False, prompt='a', most=40)
        self.check(Answer(path, body).whole(), want, tokens, 'text', False)
        self.assertEqual(self.numbers()['ds41_emitted_tokens_total'] - before['ds41_emitted_tokens_total'],
                         len(want.tokens))
        self.stop()

    def test_marks_with_other_numbers(self):
        self.shifted()
        self.start()
        dice = random.Random(11)
        for kind in 'text', 'chat', 'message':
            for streams in False, True:
                for thinks in (False, True) if kind != 'text' else (False,):
                    with self.subTest(kind=kind, streams=streams, thinks=thinks):
                        self.ask(dice, kind, streams, prompt=words(dice, 50), most=60, thinks=thinks)
        turns = [('system', 'be kind'), ('user', 'yes?'), ('assistant', 'no'), ('user', 'why?')]
        for kind in 'chat', 'message': self.ask(dice, kind, True, prompt=turns, most=60)
        self.stop()

    def test_tool_calls(self):
        self.shifted()
        schema = {'type': 'object', 'properties': {'name': {'type': 'string'}, 'id': {'type': 'integer'}}}
        tool = {'name': 'look_up', 'description': 'Finds a "thing"', 'parameters': schema}
        prompt = [START, self.marks['<｜System｜>'], *marked(self.marks, TOOLS % json.dumps(tool)),
                  self.marks['<｜User｜>'], *tokens_of('Which one?'), self.marks['<｜Assistant｜>'], self.marks['</think>']]
        # The same characters without the mark are no call.
        text = ('I look.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="look_up">\n'
                '<｜DSML｜ parameter name="name" string="true">an "übel" \\ <b>\n</｜DSML｜ parameter>\n'
                '<｜DSML｜ parameter name="id" string="false">42</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n'
                '<｜DSML｜ invoke name="look_up">\n<｜DSML｜ parameter name="id" string="false">[1, {"a": null}]'
                '</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>')
        calls = [('look_up', {'name': 'an "übel" \\ <b>\n', 'id': 42}), ('look_up', {'id': [1, {'a': None}]})]
        plain = [*prompt[:-3], *tokens_of('!'), *prompt[-2:]]
        self.start(told=[(prompt, [*marked(self.marks, text), END]), (plain, [*tokens_of(text), END])])
        for asks, tokens, want in ('Which one?', prompt, ('I look.', calls)), ('Which one!', plain, (text, [])):
            for kind in 'chat', 'message':
                for streams in False, True:
                    with self.subTest(asks=asks, kind=kind, streams=streams):
                        body = {'model': 'toy', 'max_tokens': 2000, 'stream': streams, 'temperature': 0.0,
                                'messages': [{'role': 'user', 'content': asks}]}
                        if kind == 'chat':
                            path, body['reasoning_effort'] = '/v1/chat/completions', 'none'
                            body['tools'] = [{'type': 'function', 'function': tool}]
                            if streams: body['stream_options'] = {'include_usage': True}
                        else:
                            path = '/v1/messages'
                            body['tools'] = [{**{name: tool[name] for name in ('name', 'description')},
                                              'input_schema': schema}]
                        answer = Answer(path, body).whole()
                        self.assertEqual(answer.status, 200, answer.bytes)
                        said, found, why, used = getattr(self, f'calls_{kind}')(answer, streams)
                        self.assertEqual((said, found), want)
                        self.assertEqual(why, 'stop' if not want[1] else 'tool_calls' if kind == 'chat' else 'tool_use')
                        self.assertEqual(used, len(tokens))
        self.stop()

    def calls_chat(self, answer, streams):
        """The text of a chat's answer, the calls in it, why it ends, and how long the prompt was."""
        if not streams:
            body = json.loads(answer.bytes)
            said, why = body['choices'][0]['message'], body['choices'][0]['finish_reason']
            calls = [call['function'] for call in said.get('tool_calls') or []]
            return (said.get('content') or '', [(call['name'], json.loads(call['arguments'])) for call in calls], why,
                    body['usage']['prompt_tokens'])
        events = [data for _, data in answer.events()]
        self.assertEqual(events.pop(), '[DONE]')
        text, calls, why, used = '', [], None, None
        for event in events:
            if event.get('usage'): used = event['usage']['prompt_tokens']
            for choice in event['choices']:
                why = choice['finish_reason'] or why
                text += choice['delta'].get('content') or ''
                for call in choice['delta'].get('tool_calls') or []:
                    if call['index'] == len(calls): calls.append([call['function']['name'], ''])
                    self.assertEqual(call['index'], len(calls) - 1)
                    calls[-1][1] += call['function'].get('arguments') or ''
        return text, [(name, json.loads(arguments)) for name, arguments in calls], why, used

    def calls_message(self, answer, streams):
        """The same of a message."""
        why = {'end_turn': 'stop'}
        if not streams:
            body = json.loads(answer.bytes)
            text = ''.join(block['text'] for block in body['content'] if block['type'] == 'text')
            calls = [(block['name'], block['input']) for block in body['content'] if block['type'] == 'tool_use']
            ends = why.get(body['stop_reason'], body['stop_reason'])
            return text, calls, ends, self.message_usage(body['usage'])['prompt']
        text, calls, ends, usage = '', [], None, {}
        for name, data in answer.events():
            if name == 'message_start': usage.update(data['message']['usage'])
            if name == 'message_delta': usage.update(data['usage']); ends = data['delta']['stop_reason']
            if name == 'content_block_start' and data['content_block']['type'] == 'tool_use':
                calls.append([data['content_block']['name'], ''])
            if name == 'content_block_delta':
                if data['delta']['type'] == 'text_delta': text += data['delta']['text']
                else: calls[-1][1] += data['delta']['partial_json']
        calls = [(name, json.loads(arguments)) for name, arguments in calls]
        return text, calls, why.get(ends, ends), self.message_usage(usage)['prompt']

    def test_drafts(self):
        # Whatever the drafter says, the answers are the same.
        for right, missing, manner in (100, 0, 0), (0, 0, 2), (50, 30, 3):
            with self.subTest(right=right, missing=missing, manner=manner):
                self.start(right=right, missing=missing, manner=manner)
                self.ask(random.Random(12), 'text', True, prompt=words(random.Random(13), 40), most=600)
                self.at_once(8, 2)
                found = self.numbers()
                drafts, taken = found['ds41_draft_tokens_total'], found['ds41_accepted_tokens_total']
                print(f'right {right}: {drafts:.0f} drafts, {taken:.0f} taken, '
                      f'{found["ds41_emitted_tokens_total"]:.0f} tokens', file=sys.stderr)
                self.assertGreater(drafts, 0)
                self.assertLessEqual(taken, drafts)
                if right == 100: self.assertGreater(taken, 0.8 * drafts)
                self.stop()

    def test_a_ring_of_cables(self):
        for rank in range(4):
            (self.home(rank) / 'lib').mkdir()
            (self.home(rank) / 'lib' / 'libsparknet_roce.so').write_text('no library')
            (self.home(rank) / 'cables.map').write_text('which card leads where')
        self.start(DS41_SPARKNET_MAP='~/cables.map', DS41_SPARKNET_LIB_DIR='~/lib')
        self.ask(random.Random(10), 'chat', True, prompt='by cable', most=60)
        self.stop()

    def test_each_interface(self):
        self.start()
        dice = random.Random(1)
        for kind in 'text', 'chat', 'message':
            for streams in False, True:
                for thinks in (False, True) if kind != 'text' else (False,):
                    for prompt in words(dice, 3), words(dice, 700), words(dice, 9000):
                        for most in 1, 60:
                            with self.subTest(kind=kind, streams=streams, thinks=thinks, prompt=len(prompt), most=most):
                                self.ask(dice, kind, streams, prompt=prompt, most=most, thinks=thinks)
        # The prompt's tokens as numbers, and a system message.
        self.ask(dice, 'text', False, prompt=[START, *tokens_of('numbers')], most=30)
        self.ask(dice, 'chat', True, prompt=[('system', 'be kind'), ('user', 'yes?')], most=30)
        self.ask(dice, 'message', True, prompt=[('system', 'be kind'), ('user', 'yes?')], most=30)
        self.stop()

    SCHEMA = {'type': 'object', 'properties': {'name': {'type': 'string', 'maxLength': 30}, 'id': {'type': 'integer'}},
              'required': ['name', 'id'], 'additionalProperties': False}

    def held(self, kind, asks, schema, thinks, streams, most=2000):
        """A path and a body whose answer has to follow a schema."""
        body = {'model': 'toy', 'stream': streams, 'temperature': 0.0}
        form = {'name': 'it', 'schema': schema, 'strict': True}
        if kind == 'chat':
            body.update(max_tokens=most, messages=[{'role': 'user', 'content': asks}],
                        reasoning_effort='high' if thinks else 'none',
                        response_format={'type': 'json_schema', 'json_schema': form})
            if streams: body['stream_options'] = {'include_usage': True}
            return '/v1/chat/completions', body
        body.update(max_output_tokens=most, input=asks, reasoning={'effort': 'high' if thinks else 'none'},
                    text={'format': {'type': 'json_schema', **form}})
        return '/v1/responses', body

    def got(self, kind, answer, streams):
        """The text, the thoughts, whether the answer is whole, and how many tokens it took."""
        self.assertEqual(answer.status, 200, answer.bytes)
        if kind == 'chat':
            text, thought, why, usage = getattr(self, f'chat_{"stream" if streams else "whole"}')(answer)
            return text, thought, why == 'stop', usage['written']
        if streams:
            last = answer.events()[-1][1]['response']
            self.assertIn(last['status'], ('completed', 'incomplete'), answer.bytes)
        else: last = json.loads(answer.bytes)
        found = {'message': '', 'reasoning': ''}
        for item in last['output']:
            found[item['type']] += ''.join(part['text'] for part in item.get('content') or item.get('summary') or [])
        return found['message'], found['reasoning'], last['status'] == 'completed', last['usage']['output_tokens']

    def test_answers_with_a_schema(self):
        """The toy wants to say something that fits, or something else. What comes has to fit in any case."""
        self.shifted()
        def prompt(asks, thinks):
            effort = 75 if thinks else None
            whole, plain = talk(self.marks, [('user', asks)], effort), talk(self.marks, [('user', asks)])
            # The system message says it, after how much to think.
            start = whole[:len(whole) - len(plain) + 1] if thinks else [START, self.marks['<｜System｜>']]
            return [*start, *tokens_of(told_form(self.SCHEMA)), *whole[len(start) if thinks else 1:]]
        fits = '{"name": "an \\"übel\\" \\u00e9", "id": -42}'
        self.start(told=[
            (prompt('one', False), tokens_of(fits)), (prompt('two', False), tokens_of('Sure! Here you go: {"name": 1}')),
            (prompt('one', True), [*tokens_of('{"no": 1} is not it.'), self.marks['</think>'], *tokens_of(fits)]),
            (prompt('two', True), [*tokens_of('Hm.'), self.marks['</think>'], *tokens_of('\n\nSure!'), END])])
        for kind in 'chat', 'response':
            for streams in False, True:
                for thinks in False, True:
                    for asks in 'one', 'two':
                        with self.subTest(kind=kind, streams=streams, thinks=thinks, asks=asks):
                            path, body = self.held(kind, asks, self.SCHEMA, thinks, streams)
                            text, thought, whole, used = self.got(kind, Answer(path, body).whole(), streams)
                            self.assertTrue(whole)
                            self.assertEqual(thought, '' if not thinks else '{"no": 1} is not it.' if asks == 'one' else 'Hm.')
                            self.assertTrue(follows(json.loads(text), self.SCHEMA), text)
                            if asks == 'one':
                                # Nothing more may come after the last brace, so no token ends the text.
                                self.assertEqual(text, fits)
                                self.assertEqual(used, len(fits.encode()) + (len(thought) + 1 if thinks else 0))
        # Any object, and what can't be.
        for form, stop, tool in (({'type': 'json_schema', 'json_schema': {'name': 'it', 'schema': {'type': 'text'}}}, None, None),
                                 ({'type': 'json_object'}, 'x', None), ({'type': 'json_object'}, None, 'required')):
            path, body = self.held('chat', 'one', {}, False, False)
            body['response_format'] = form
            if stop: body['stop'] = stop
            if tool: body.update(tool_choice=tool, tools=[{'type': 'function', 'function': {'name': 'f', 'parameters': {}}}])
            answer = Answer(path, body).whole()
            self.assertEqual(answer.status, 400, answer.bytes)
        self.works()
        self.stop()

    def test_schemas_at_once(self):
        """Clients with schemas and without at the same time. All of the first get what their schema allows."""
        self.start(right=60, missing=10)
        failures, counts = [], {'whole': 0, 'cut': 0}

        def client(number):
            dice = random.Random(900 + number)
            for turn in range(8):
                schema, streams, thinks = some_schema(dice), dice.random() < 0.5, dice.random() < 0.2
                kind, most = dice.choice(['chat', 'response']), dice.choice([3, 30, 400, 400, 400])
                try:
                    path, body = self.held(kind, words(dice, dice.choice([1, 40, 1500])), schema, thinks, streams, most)
                    text, _, whole, used = self.got(kind, Answer(path, body).whole(), streams)
                    if used > most: raise AssertionError(f'{used} tokens, and not {most}')
                    if whole and not follows(json.loads(text), schema): raise AssertionError(f'{text} for {schema}')
                    if not whole and used < most: raise AssertionError(f'{text} for {schema} ends too soon')
                    counts['whole' if whole else 'cut'] += 1
                except Exception as wrong:
                    failures.append(f'client {number}, turn {turn}, {kind}: {type(wrong).__name__} {wrong}'[:600])

        threads = [threading.Thread(target=client, args=(number,)) for number in range(8)]
        for one in threads: one.start()
        self.at_once(6, 5)
        for one in threads: one.join()
        self.assertEqual(failures, [], self.logs())
        print(counts, file=sys.stderr)
        self.assertGreater(counts['whole'], 20)
        self.assertGreater(counts['cut'], 5)
        self.works()
        self.stop()

    def response(self, answer, streams):
        """The response that a client got, and what a stream says has to be the same."""
        self.assertEqual(answer.status, 200, answer.bytes)
        if not streams: return json.loads(answer.bytes)
        events = answer.events()
        for at, (name, data) in enumerate(events):
            self.assertEqual((name, data['sequence_number']), (data['type'], at))
        names = [name for name, _ in events]
        self.assertEqual(names[:2], ['response.created', 'response.in_progress'])
        last = events[-1][1]['response']
        self.assertEqual(names[-1], f'response.{last["status"]}')
        self.assertEqual([data['item'] for name, data in events if name == 'response.output_item.done'], last['output'])
        text = ''.join(data['delta'] for name, data in events if name == 'response.output_text.delta')
        self.assertEqual(text, ''.join(part['text'] for item in last['output'] for part in item['content']))
        return last

    def test_responses(self):
        """`/v1/responses`: a conversation whose answers the server keeps, whole and as streams. Then a client cancels
        one that is over, deletes one, and goes on from the others."""
        self.start()
        dice, turns, made = random.Random(7), [], []
        for at in range(8):
            streams, said, most = at % 2 == 1, words(dice, dice.choice([5, 700, 6000])), dice.choice([40, 120, 300])
            turns.append(('user', said))
            tokens = talk(self.marks, turns)
            want = Wanted(self.model.says(tokens, most), most)
            body = {'input': said, 'stream': streams, 'max_output_tokens': most, 'temperature': 0,
                    'reasoning': {'effort': 'none'}, **({'previous_response_id': made[-1]['id']} if made else {})}
            one = self.response(Answer('/v1/responses', body).whole(), streams)
            text = ''.join(part['text'] for item in one['output'] for part in item['content'])
            status = 'completed' if want.why == 'stop' else 'incomplete'
            self.assertEqual((text, one['status']), (want.text, status))
            usage = one['usage']
            self.assertEqual((usage['input_tokens'], usage['output_tokens']), (len(tokens), len(want.tokens)))
            # It is there as soon as its client has it.
            self.assertEqual(Answer(f'/v1/responses/{one["id"]}').json(), one)
            made.append(one)
            # An answer without a text leaves nothing in the conversation.
            if text: turns.append(('assistant', text))
        self.assertEqual(len({one['id'] for one in made}), len(made))

        first, second, last = made[0]['id'], made[1]['id'], made[-1]['id']
        no = Answer(f'/v1/responses/{first}/cancel', {}).whole()
        self.assertEqual(no.status, 400)
        self.assertIn(b'Only background responses can be cancelled', no.bytes)
        gone = Answer(f'/v1/responses/{second}', method='DELETE').json()
        self.assertEqual((gone['id'], gone['deleted']), (second, True))
        for answer in (Answer(f'/v1/responses/{second}'), Answer(f'/v1/responses/{second}', method='DELETE'),
                       Answer('/v1/responses', {'input': 'and?', 'previous_response_id': second})):
            self.assertIn(answer.whole().status, (400, 404))
            self.assertIn(second.encode(), answer.bytes)
        # The later ones still have all of the conversation.
        turns.append(('user', 'and?'))
        tokens = talk(self.marks, turns)
        want = Wanted(self.model.says(tokens, 60), 60)
        body = {'input': 'and?', 'previous_response_id': last, 'max_output_tokens': 60, 'temperature': 0,
                'reasoning': {'effort': 'none'}}
        one = self.response(Answer('/v1/responses', body).whole(), False)
        text = ''.join(part['text'] for item in one['output'] for part in item['content'])
        self.assertEqual(text, want.text)
        self.assertEqual(one['usage']['input_tokens'], len(tokens))
        self.assertEqual(Answer(f'/v1/responses/{first}').json(), made[0])
        self.works()
        self.stop()

    def test_bytes_that_are_no_letters(self):
        self.start(words=ALL)
        dice = random.Random(2)
        for kind in 'text', 'chat', 'message':
            for streams in False, True:
                for _ in range(4):
                    with self.subTest(kind=kind, streams=streams): self.ask(dice, kind, streams, most=200)
        self.stop()

    def test_requests_that_come_together(self):
        """Five requests within 4 ms run in one pass, though the engine has the first before the others are there. If the
        computer is busy they may take longer to come, so this may need some tries."""
        self.start()
        dice, steps = random.Random(5), []
        while 1 not in steps and len(steps) < 100:
            asked = [self.request(dice, 'text', False, prompt=words(dice, 5), most=1) for _ in range(5)]
            before, answers = self.numbers()['ds41_steps_total'], []
            for path, body, _, _ in asked:
                answers.append(Answer(path, body))
                time.sleep(0.0006)
            for answer, (_, _, tokens, want) in zip(answers, asked):
                self.check(answer.whole(), want, tokens, 'text', False)
            steps.append(self.numbers()['ds41_steps_total'] - before)
        self.assertIn(1, steps)
        self.stop()

    def test_many_at_a_time(self):
        self.start()
        self.at_once(16, 6)
        self.stop()

    def at_once(self, clients, each=1, **how):
        """So many clients, and each has so many requests."""
        failures, count = [], [0]

        def client(number):
            dice = random.Random(100 + number)
            for turn in range(each):
                kind, streams = dice.choice(['text', 'chat', 'message']), dice.random() < 0.5
                thinks = kind != 'text' and dice.random() < 0.3
                try:
                    path, body, tokens, want = self.request(dice, kind, streams, thinks=thinks, **how)
                    who = (f'client {number}, request {turn}, {kind}, stream {streams}, {len(tokens)} tokens and '
                           f'{len(want.tokens)} more')
                    self.check(self.patient(path, body, who), want, tokens, kind, streams, thinks)
                    count[0] += 1
                except Exception as wrong:
                    failures.append(f'client {number}, {kind}, stream {streams}: {type(wrong).__name__} {wrong}'[:600])

        threads = [threading.Thread(target=client, args=(number,)) for number in range(clients)]
        for one in threads: one.start()
        for one in threads: one.join()
        self.assertEqual(failures, [], self.logs())
        self.assertEqual(count[0], clients * each)

    def patient(self, path, body, who):
        """The whole answer. If nothing comes for too long, that is an error. But first this says what the engine does,
        and whether the answer comes at all: a slow computer and a request that is forgotten look alike until then."""
        def say(what):
            print(f'{time.strftime("%T")} {who}: {what}', file=sys.stderr, flush=True)

        began, answer = time.monotonic(), Answer(path, body)
        if 'TALK' in os.environ: say(f'from port {answer.socket.getsockname()[1]}')
        try:
            answer.whole()
        except TimeoutError:
            say(f'nothing for {SOON} s, {len(answer.bytes)} bytes before that, port {answer.socket.getsockname()[1]}')
            for _ in range(2):
                with contextlib.suppress(OSError):
                    say({name: value for name, value in self.numbers().items() if value and 'bucket' not in name})
                time.sleep(5)
            answer.socket.settimeout(10 * SOON)
            try: answer.whole()
            except TimeoutError: say(f'nothing for {10 * SOON} s more')
            else: say(f'it came after {time.monotonic() - began:.0f} s in all')
            raise
        if 'TALK' in os.environ: say(f'{time.monotonic() - began:.1f} s')
        return answer

    def memory(self):
        """How many KiB of its own each rank's engine has in memory: those in pages of the usual size, and those in huge
        ones."""
        found = []
        for rank in range(4):
            said = Path(f'/proc/{self.child(rank, "engine")}/smaps_rollup').read_text()
            own, huge = (int(re.search(rf'^{name}:\s+(\d+) kB', said, re.M)[1])
                         for name in ('Anonymous', 'AnonHugePages'))
            found.append((own - huge, huge))
        return found

    def test_the_memory_stays_the_same(self):
        self.start()
        if 'qemu' in os.path.basename(os.readlink(f'/proc/{self.child(0, "engine")}/exe')):
            self.stop()
            self.skipTest("QEMU's user mode itself keeps about 40 KiB for each thread that has ended")
        count, seen = max(1, int(os.environ.get('REQUESTS', 512)) // 64), [self.memory()]
        # A greedy request has tables of 3.4 MiB for its drafts. No more than eight have them at once later.
        self.at_once(8, prompt='one two three four', most=300, sampled=False)
        # Eight times the same requests, each time from eight clients. The first time is the one that needs new memory.
        for turn in range(8):
            self.at_once(8, count)
            seen.append(self.memory())
            print(f'after {(turn + 1) * 8 * count} requests: {seen[-1]} KiB', file=sys.stderr, flush=True)
        for rank in range(4):
            said = f'rank {rank}, in KiB: {[one[rank] for one in seen]}'
            (before, huge), (after, more) = seen[2][rank], seen[-1][rank]
            self.assertLess(after - before, 1024 + (before + huge) // 50, said)
            # The allocator takes 2 MiB at once, and where they lie the kernel may give one page for all of them.
            self.assertLessEqual(more - huge, 2048, said)
        self.stop()

    def test_the_same_start_again(self):
        self.start()
        dice = random.Random(3)
        prompt = words(dice, 5000)
        self.ask(dice, 'chat', False, prompt=prompt, most=30, sampled=False, thinks=False)
        # The same once more needs nearly nothing of its prompt. Another end needs only that.
        self.ask(dice, 'chat', False, prompt=prompt, most=30, sampled=False, thinks=False, cached=4000)
        self.ask(dice, 'message', True, prompt=prompt, most=30, sampled=False, thinks=False, cached=4000)
        # A conversation goes on from its last answer.
        turns, before = [('user', words(dice, 3000))], 0
        for _ in range(5):
            path, body, tokens, want = self.request(dice, 'chat', True, prompt=turns, most=90)
            self.check(Answer(path, body).whole(), want, tokens, 'chat', True, cached=before)
            before = len(tokens) // 2
            turns = turns + [('assistant', want.text), ('user', words(dice, 200))]
        # Somebody with another salt gets nothing of it.
        path, body, tokens, want = self.request(dice, 'text', False, prompt=prompt, most=5)
        self.check(Answer(path, body).whole(), want, tokens, 'text', False)
        usage = self.check(Answer(path, {**body, 'cache_salt': 'other'}).whole(), want, tokens, 'text', False)
        self.assertEqual(usage['cached'], 0)
        self.stop()

    def test_rows_that_run_again(self):
        """A long prompt like an earlier one, but with another end. No checkpoint fits, so it takes over rows of the
        other slot and runs some of them again. `docs/running.md` has the same for a first look at four Sparks."""
        self.start()
        def resumed(): return self.numbers()['ds41_prefix_requests_total{outcome="resume"}']
        dice = random.Random(17)
        for total, shared, begins in (5228, 5227, 128), (6000, 4000, 896), (9000, 2688, 128), (6000, 2687, 0):
            with self.subTest(total=total, shared=shared):
                one = [START, *(dice.randrange(FIRST, FEW) for _ in range(total - 1))]
                other = one[:shared] + [token + 1 if token < FEW - 1 else FIRST for token in one[shared:]]
                before = resumed()
                for prompt, salt in (one, 'one'), (other, 'one'), (other, 'other'):
                    path, body, tokens, want = self.request(dice, 'text', False, prompt=prompt, most=20, sampled=False)
                    body['cache_salt'] = f'{salt} {total} {shared}'
                    usage = self.check(Answer(path, body).whole(), want, tokens, 'text', False)
                    self.assertEqual(usage['cached'], begins if prompt is other and salt == 'one' else 0)
                self.assertEqual(resumed() - before, 1 if begins else 0)
        self.stop()

    def test_what_the_guide_says(self):
        """The commands of `docs/running.md` for long prompts that begin alike, as they stand there. `TOKENIZER=FILE` is
        a real `tokenizer.json`, whose tokens are longer."""
        guide = (HERE.parent / 'docs' / 'running.md').read_text().split('### Long prompts that begin alike\n')[1]
        lines = guide.split('```sh\n')[1].split('```')[0]
        self.assertEqual(lines.count(':8199/'), 2)
        file = os.environ.get('TOKENIZER')
        self.start(**({'DS41_TOKENIZER': file} if file else {}))
        done = subprocess.run(['bash', '-c', lines.replace(':8199/', f':{PORT}/')], capture_output=True, text=True,
                              timeout=600 * SLOWER)
        print(done.stdout + done.stderr, file=sys.stderr, flush=True)
        *answers, exact, checkpoint, resume, miss = done.stdout.splitlines()
        answers = [json.loads(answer) for answer in answers if answer]
        for one in answers: self.assertGreaterEqual(one['usage']['prompt_tokens'], 5228)
        cached = [one['usage']['prompt_tokens_details']['cached_tokens'] for one in answers]
        self.assertEqual(len(cached), 3)
        self.assertEqual((cached[0], cached[1] > 0, cached[1] % 128, cached[2]), (0, True, 0, 0), cached)
        self.assertEqual(answers[1]['choices'][0]['text'], answers[2]['choices'][0]['text'])
        self.assertEqual(resume, 'ds41_prefix_requests_total{outcome="resume"} 1')
        self.stop()

    def test_the_first_question_of_the_guide(self):
        """The command of `docs/running.md` that asks for the first answer. Without its `reasoning_effort` there are
        only thoughts, as the guide says."""
        guide = (HERE.parent / 'docs' / 'running.md').read_text().split('## 5. The start\n')[1]
        command = next(block.split('```')[0] for block in guide.split('```sh\n') if block.startswith('curl '))
        effort = '"reasoning_effort": 0, '
        self.assertEqual((command.count(':8199/'), command.count(effort)), (1, 1))
        self.start()
        for command, there, missing in ((command, 'content', 'reasoning_content'),
                                        (command.replace(effort, ''), 'reasoning_content', 'content')):
            done = subprocess.run(['bash', '-c', command.replace(':8199/', f':{PORT}/')], capture_output=True,
                                  text=True, timeout=100 * SLOWER)
            print(done.stdout, file=sys.stderr, flush=True)
            self.assertNotIn('\n', done.stdout.strip())
            message = json.loads(done.stdout)['choices'][0]['message']
            self.assertTrue(message.get(there), message)
            self.assertFalse(message.get(missing), message)
        self.stop()

    def test_stop_texts(self):
        self.start()
        dice = random.Random(4)
        for round_ in range(12):
            kind = ['text', 'chat', 'message'][round_ % 3]
            prompt = words(dice, 50)
            whole = self.request(dice, kind, False, prompt=prompt, most=200, sampled=False)[3].text
            if len(whole) < 20: continue
            at = dice.randrange(5, len(whole) - 4)
            stops = [whole[at:at + dice.randrange(1, 4)], 'never said']
            if not stops[0].strip(): continue
            for streams in False, True:
                with self.subTest(kind=kind, stop=stops[0], streams=streams):
                    self.ask(dice, kind, streams, prompt=prompt, most=200, sampled=False, stops=stops)
        self.works()
        self.stop()

    def test_a_client_that_goes_away(self):
        self.start()
        dice = random.Random(5)
        # Twice as many as there are slots, and all want tokens for hours.
        gone = []
        for prompt, events in [('short', 3), (words(dice, 60000), 0), ('short', 10), (words(dice, 30000), 0)] * 3:
            path, body, _, _ = self.request(dice, 'text', True, prompt=prompt, most=30, sampled=False)
            gone.append(Answer(path, {**body, 'max_tokens': 90000 - len(prompt), 'ignore_eos': True}))
            if len(gone) <= 4: gone[-1].until(events)
            time.sleep(0.1)
        for answer in gone: answer.leave()
        # Their slots are free again.
        self.works()
        self.at_once(6)
        self.stop()

    def huge(self):
        """A request that takes seconds to read. It has more tokens than the model takes."""
        arguments = '{' + ','.join(f'"a{nth}":1' for nth in range(HUGE)) + '}'
        call = {'id': 'one', 'type': 'function', 'function': {'name': 'read', 'arguments': arguments}}
        return {'max_tokens': 5, 'messages': [{'role': 'user', 'content': 'Read.'},
                                              {'role': 'assistant', 'content': '', 'tool_calls': [call]},
                                              {'role': 'tool', 'tool_call_id': 'one', 'content': 'Done.'}]}

    def test_huge_requests_beside_a_stream(self):
        """It takes seconds to read a request with many megabytes. The others go on meanwhile, and get their answers."""
        self.start()
        huge = self.huge()
        stream = Stream()
        stream.start()
        time.sleep(1)
        # One alone, for its time.
        began = time.monotonic()
        one = Answer('/v1/chat/completions', huge, limit=300 * SLOWER).whole()
        alone = time.monotonic() - began
        self.assertEqual(one.status, 400, one.bytes[:300])
        # Three at once, and one whose client goes away. Only one thread reads such requests.
        began = time.monotonic()
        several = [Answer('/v1/chat/completions', huge, limit=300 * SLOWER) for _ in range(4)]
        several.pop().leave()
        small, waits = 0, 0
        for answer in several: answer.socket.setblocking(False)
        def has_one():
            for answer in several:
                with contextlib.suppress(BlockingIOError): answer.more()
            return any(answer.status for answer in several)
        while not has_one():
            asked = time.monotonic()
            self.assertEqual(Answer('/health').whole().status, 200)
            self.works()
            small, waits = small + 1, max(waits, time.monotonic() - asked)
        for answer in several:
            answer.socket.setblocking(True)
            answer.whole()
            self.assertEqual((answer.status, answer.bytes), (400, one.bytes))
        gap = stream.gap(began, time.monotonic()) / 1e3
        print(f'a huge request takes {alone:.2f} s, meanwhile {small} small ones take {waits:.2f} s at most, and a stream '
              f'stands still for {gap:.2f} s at most ... ', end='', file=sys.stderr, flush=True)
        self.assertGreater(small, 1)
        self.assertLess(gap, alone / 3)
        self.assertLess(waits, alone / 2)
        stream.over = True
        stream.join(20 * SLOWER)
        self.works()
        self.stop()

    def starve(self, enough, most):
        """Halts rank 0 again and again, so that it gets hardly any CPU. It ends when an answer of another rank has lain
        in its socket for `enough` seconds, or after `most` seconds. Gives the longest time that one lay there."""
        runs_for, halted = (int(number) / 1000 for number in os.environ.get('STARVE', '20,1000').split(','))
        # Rank 0 has a port for each other rank.
        pid, links = self.child(0, 'engine'), tuple(f':{MEETING + 100 + rank:04X}' for rank in (1, 2, 3))
        began, since, before, longest = time.time(), None, None, 0
        halts, lay, looks, said = 0, 0, 0, 0
        try:
            while longest < enough and time.time() - began < most:
                if time.time() - began >= said:
                    print(f'after {time.time() - began:.0f} s: halted {halts} times, an answer lay there {lay} times, '
                          f'rank 0 looked {looks} times, {longest:.0f} s at most', file=sys.stderr, flush=True)
                    said += 60
                os.kill(pid, signal.SIGSTOP)
                # Rank 0 reads its own mover's answers in the same look. As long as it reads nothing, it hasn't looked.
                read = Path(f'/proc/{pid}/io').read_text().split('syscr: ')[1].split()[0]
                rows = [line.split() for line in Path('/proc/net/tcp').read_text().splitlines()[1:]]
                waits = any(row[1].endswith(links) and row[3] == '01' and int(row[4].split(':')[1], 16) for row in rows)
                halts, lay, looks = halts + 1, lay + waits, looks + (read != before)
                if not waits or read != before: since = time.time() if waits else None
                before = read
                time.sleep(halted)
                if since: longest = max(longest, time.time() - since)
                os.kill(pid, signal.SIGCONT)
                time.sleep(runs_for)
        finally:
            with contextlib.suppress(ProcessLookupError): os.kill(pid, signal.SIGCONT)
        return longest

    def test_a_rank_0_without_a_cpu(self):
        """Rank 0 gets hardly any CPU while long requests come and others are answered. It may be slow, but no rank may be
        called late, and all goes on as before in the end.

        Until rank 0 read requests on threads, the answers of the other ranks lay in its sockets for more than 30 seconds
        here, longer than they have for one. Now it looks there every few seconds. The tests with strace hold it on purpose
        for that long, and show that it looks once more before it calls a rank late."""
        self.start()
        dice, gone, found = random.Random(5), [], []

        def halt():
            # If rank 0 ends meanwhile, nothing is found.
            with contextlib.suppress(OSError): found.append(self.starve(35, 60))

        thread = threading.Thread(target=halt)
        for prompt, events in [('short', 3), ('short', 10), *[(words(dice, 60000), 0)] * 6]:
            path, body, _, _ = self.request(dice, 'text', True, prompt=prompt, most=30, sampled=False)
            body = {**body, 'max_tokens': 90000 - len(prompt), 'ignore_eos': True}
            gone.append(Answer(path, body, limit=900 * SLOWER))
            if events: gone[-1].until(events)
            if len(gone) == 2: thread.start()
        thread.join()
        self.assertTrue(found, 'rank 0 has ended' + self.logs())
        for answer in gone: answer.leave()
        self.works()
        self.at_once(6)
        self.stop()

    def busy(self):
        """Five streams, and the movers' next answer is always there already when rank 0 looks. In QEMU it is so slow by
        itself. Natively each of its `ppoll`s begins 30 ms late, and the toys need less for an order."""
        self.settings['DS41_MAX_SLOTS'] = '8'
        if STRACE: self.hold('ppoll:delay_enter=30000', shows=32)
        self.start()
        streams = []
        for number in range(5):
            path, body, _, _ = self.request(random.Random(number), 'text', True, prompt=f'{number} streams', most=300,
                                            sampled=False)
            streams.append(Answer(path, {**body, 'max_tokens': 50000, 'ignore_eos': True}, limit=200 * SLOWER))
        for stream in streams: stream.until(20)
        return streams

    @unittest.skipUnless(STRACE or SLOWER > 1, 'this needs strace, or an engine that is slow')
    def test_a_client_while_rank_0_is_busy(self):
        """Another client gets its first word after a few passes, though the movers' next answer is always there already."""
        streams = self.busy()
        path, body, tokens, want = self.request(random.Random(6), 'text', True, prompt='one more', most=20, sampled=False)
        before, asked = streams[0].bytes.count(b'\n\n'), time.monotonic()
        answer = Answer(path, body, limit=60 * SLOWER)
        answer.until(1)
        took = time.monotonic() - asked
        # The first stream has had a token in each pass. Read what came until now, and one pass more.
        streams[0].until(streams[0].bytes.count(b'\n\n') + 1)
        passes = streams[0].bytes.count(b'\n\n') - before
        print(f'after {passes} passes, {took:.2f} s ... ', end='', file=sys.stderr, flush=True)
        self.assertLess(passes, 60, f'the first word came after {took:.1f} s')
        self.check(answer.whole(), want, tokens, 'text', True)
        for stream in streams: stream.leave()
        self.works()
        self.stop()

    @unittest.skipUnless(STRACE or SLOWER > 1, 'this needs strace, or an engine that is slow')
    def test_a_stop_while_rank_0_is_busy(self):
        """Rank 0 hears the word to stop as well, before it gives more orders. The streams have 5 seconds more then, and
        end with an error."""
        streams = self.busy()
        # Somebody has to read, or rank 0 gives the clients up.
        for stream in streams: threading.Thread(target=stream.whole, daemon=True).start()
        began = time.monotonic()
        self.stop()
        print(f'it took {time.monotonic() - began:.1f} s ... ', end='', file=sys.stderr, flush=True)
        if not STRACE: return
        calls = self.calls()
        # The end of file 0 is that word, and the engine says in file 2 that it has heard it.
        told = next(at for at, line in enumerate(calls) if line.startswith('ppoll(') and '{fd=0, revents=' in line)
        heard = next(at for at, line in enumerate(calls) if at > told and line.startswith('write(2,'))
        orders = sum(line.startswith('write(3,') for line in calls[told:heard])
        self.assertLessEqual(orders, 1, 'it gave so many orders before it heard the word')

    @unittest.skipUnless(STRACE, 'this needs strace')
    def test_held_in_a_turn(self):
        """Rank 0 is held for 35 seconds while it prepares a request and the others work on an order. They have 30 for
        that. Their answers are there when it goes on, so it has to look before it calls anyone late."""
        # `prepare` asks for a random number, and `door` for five each time that a request goes to the engine or a
        # connection closes. So the question of `start.sh` needs 11, the first request here 6, and the 18th is the
        # second request's. This request is a stream, so rank 0 sends the start of it before it looks at its sockets,
        # and each `sendto` takes 1 ms here. That is too long for a wait that ends 20 microseconds after the turn
        # began. The others answer late, so that rank 0 waits for them when it is held.
        self.hold('getrandom:delay_enter=35000000:when=18', 'sendto:delay_exit=1000',
                  others=['sendto:delay_enter=50000'])
        self.start()
        dice = random.Random(9)
        path, body, _, _ = self.request(dice, 'text', True, prompt='a stream', most=300, sampled=False)
        stream = Answer(path, {**body, 'max_tokens': 90000, 'ignore_eos': True}, limit=200 * SLOWER)
        stream.until(20)
        path, body, tokens, want = self.request(dice, 'text', True, prompt='another one', most=20, sampled=False)
        self.check(Answer(path, body, limit=200 * SLOWER).whole(), want, tokens, 'text', True)
        calls = self.calls()
        held = next(at for at, line in enumerate(calls) if 'getrandom(' in line and 'DELAYED' in line)
        # Each rank answers with a message that begins with 12 bytes.
        links = {line.split(',')[0][9:] for line in calls
                 if line.startswith('recvfrom(') and line.split(',')[2] == ' 12'}
        last = {}
        for line in calls[:held]:
            name, _, rest = line.partition('(')
            if rest.split(',')[0] in links: last[rest.split(',')[0]] = name
        self.assertIn('sendto', last.values(), 'no rank owed an answer when rank 0 was held, so this shows nothing')
        stream.until(60)
        stream.leave()
        self.works()
        self.stop()

    @unittest.skipUnless(STRACE, 'this needs strace')
    def test_held_at_the_last_order(self):
        """Rank 0 is held after it told its own mover to stop. For 5 seconds that is within the time for this order. For 18
        it isn't, but all have done the order when rank 0 goes on, so it has to look before it calls anyone late. Which
        order is the last is known from the start before. The request is always the same, or some would take more passes
        than others. It may still take some tries."""
        # The keeper would end a held engine 10 seconds after its mover, if nobody sets this.
        self.settings['DS41_STOP_TIMEOUT'] = '60'
        self.hold()
        self.start()
        self.ask(random.Random(8), 'text', False, prompt='does it still work?', most=20)
        self.stop()
        for seconds in 5, 18:
            for _ in range(6):
                orders = sum(line.startswith('write(') for line in self.calls())
                self.hold(f'write:delay_exit={seconds}000000:when={orders}')
                self.start()
                self.ask(random.Random(8), 'text', False, prompt='does it still work?', most=20)
                self.stop()
                last = [line for line in self.calls() if line.startswith('write(3,')][-1]
                if 'DELAYED' in last: break
            else: self.fail(f'rank 0 was never held for {seconds} s at its last order, so this shows nothing')

    @unittest.skipUnless(STRACE, 'this needs strace')
    def test_others_held_at_the_last_order(self):
        """The same for the other three. They have 8 seconds after rank 0's own mover. For 5 all ends well. For 12 rank 0
        says who was late, after how long, and that no client was waiting any more."""
        self.settings['DS41_STOP_TIMEOUT'] = '60'
        self.hold()
        self.start()
        self.ask(random.Random(8), 'text', False, prompt='does it still work?', most=20)
        self.stop()
        for seconds in 5, 12:
            for _ in range(6):
                orders = sum(line.startswith('write(') for line in self.calls(2))
                self.hold(others=[f'write:delay_exit={seconds}000000:when={orders}'])
                self.start()
                self.ask(random.Random(8), 'text', False, prompt='does it still work?', most=20)
                status, said = self.call('stop.sh')
                self.assertEqual(status, 0, said + self.logs())
                self.nothing_runs()
                last = [[line for line in self.calls(rank) if line.startswith('write(3,')][-1] for rank in (1, 2, 3)]
                if all('DELAYED' in line for line in last): break
            else: self.fail(f'they were never all held for {seconds} s at the last order, so this shows nothing')
            if seconds == 5: self.assertNotIn('with an error', said, self.logs())
            else:
                self.assertRegex(self.log(0), "rank 1 doesn't answer\nengine: rank 2 doesn't answer\nengine: rank 3 "
                                              "doesn't answer\nengine: it had [89] s to close its network cards, .* "
                                              "No client was waiting any more\n")
                # The others have done their order when they go on, and end well.
                wrong = [line.split()[1] for line in said.splitlines() if ', with an error: see ' in line]
                self.assertEqual(wrong, ['0'], said + self.logs())

    def test_what_is_refused(self):
        self.start()
        for path, body, status in (
            ('/v1/completions', {'prompt': 'a', 'max_tokens': 5, 'temperature': -1}, 400),
            ('/v1/completions', {'prompt': 'a', 'max_tokens': 5, 'temperature': 1, 'top_p': 1.5}, 400),
            ('/v1/completions', {'max_tokens': 5}, 400),
            ('/v1/chat/completions', {'messages': 'none'}, 400),
            ('/v1/messages', {'messages': [], 'max_tokens': 5}, 400),
            ('/v1/completions', {'prompt': [START] * 100001, 'max_tokens': 5}, 400),
        ):
            with self.subTest(path=path, body=str(body)[:60]):
                answer = Answer(path, body).whole()
                self.assertEqual(answer.status, status, answer.bytes[:300])
                self.assertIn('error', json.loads(answer.bytes))
        answer = Answer('/v1/completions', method='GET').whole()
        self.assertIn(answer.status, (404, 405))
        self.works()
        self.stop()

    def test_too_many_clients(self):
        """The server has 256 places. Another client that has said nothing yet might want no body, so it gets a head
        alone. When the others are gone, there is room again."""
        self.start()
        idle = [socket.create_connection(('127.0.0.1', PORT), timeout=SOON) for _ in range(256)]
        one = socket.create_connection(('127.0.0.1', PORT), timeout=SOON)
        said = b''
        while part := one.recv(1000): said += part
        self.assertEqual(said, b'HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\n\r\n')
        for other in one, *idle: other.close()
        late = time.monotonic() + SOON
        while True:
            try:
                if Answer('/health').whole().status == 200: break
            except ConnectionError: pass
            self.assertLess(time.monotonic(), late)
        self.works()
        self.stop()

    def test_the_token_of_an_image(self):
        """Nobody may send the token of an image's rows as it is, but the model may write it. Others notice neither."""
        dice = random.Random(3)
        bodies = {name: words(dice, count) for name, count in (('alone', 300), ('middle', 900), ('other', 200))}
        prompts = {name: [START, *tokens_of(text)] for name, text in bodies.items()}
        says = {'alone': [IMAGE, END], 'middle': [*tokens_of('before'), IMAGE, IMAGE, *tokens_of('and after'), END],
                'other': [*tokens_of(words(dice, 8000)), END]}
        self.start(told=[(prompts[name], says[name]) for name in says])
        # This one runs beside the others.
        _, body, _, _ = self.request(dice, 'text', True, prompt=bodies['other'], most=9000, sampled=False)
        other = Answer('/v1/completions', body)
        other.until(3)

        def refused(prompt):
            answer = Answer('/v1/completions', {'model': 'toy', 'prompt': prompt, 'max_tokens': 5}).whole()
            self.assertEqual(answer.status, 400, f'{answer.bytes[:300]}\n{self.logs()}')
            self.assertIn('error', json.loads(answer.bytes))

        def said(name, streams, most):
            _, body, _, _ = self.request(dice, 'text', streams, prompt=bodies[name], most=most, sampled=False)
            answer = Answer('/v1/completions', body).whole()
            self.check(answer, Wanted(says[name][:most], most), prompts[name], 'text', streams)
        for prompt in ([IMAGE], [START, *tokens_of('a picture: '), IMAGE], [IMAGE] * 700): refused(prompt)
        for streams in (False, True):
            said('alone', streams, 1)
            said('alone', streams, 20)
            said('middle', streams, 40)
        # The slot is parked. The next request goes on in it, from before the token and with other tokens.
        more = [*prompts['middle'], *tokens_of('before'), *tokens_of(' this')]
        self.ask(dice, 'text', False, cached=len(prompts['middle']) - 128, prompt=more, most=40)
        refused([*prompts['middle'], *says['middle'][:-1], *tokens_of(' this')])
        # As a text it is a word like others, also in a conversation that goes on.
        turns = [('user', bodies['middle']), ('assistant', text_of(says['middle'])), ('user', 'go on')]
        for kind in ('chat', 'message'): self.ask(dice, kind, False, prompt=turns, most=40)
        self.check(other.whole(), Wanted(says['other'], 9000), prompts['other'], 'text', True)
        self.works()
        self.stop()

    # ---- Pictures

    def shows(self, dice, kind, streams, *blocks, turns=(), **how):
        """Asks about these texts and pictures, after other turns."""
        return self.ask(dice, kind, streams, prompt=[*turns, ('user', list(blocks))], **how)

    def test_pictures(self):
        """Pictures in all three interfaces, alone and beside others, and texts that share them."""
        self.sees(9000)
        self.start()
        dice = random.Random(31)
        small, like, large = self.picture(dice), self.picture(dice), self.picture(dice, 84, 96)
        for kind in 'chat', 'message':
            for streams in False, True:
                with self.subTest(kind=kind, streams=streams):
                    self.shows(dice, kind, streams, small)
                    self.shows(dice, kind, streams, 'What is this?', small, 'And this?', like, thinks=True)
                    self.shows(dice, kind, streams, words(dice, 3000), large, words(dice, 500))
        # A conversation goes on, and has another picture. What it shares with the last one stays.
        first = [words(dice, 9000), small, 'What do you see?']
        _, _, tokens, want = self.request(dice, 'chat', False, prompt=[('user', first)], most=60, sampled=False)
        self.shows(dice, 'chat', False, *first, most=60, sampled=False)
        turns = [('user', first), ('assistant', want.text)]
        usage = self.shows(dice, 'chat', True, 'And here?', large, turns=turns, most=60, sampled=False)
        self.assertGreater(usage['cached'], 4000)
        # The same prompt, but another picture with as many rows. Only what comes before it can be shared.
        other = [first[0], like, first[2]]
        _, _, _, wanted = self.request(dice, 'chat', False, prompt=[('user', other)], most=60, sampled=False)
        self.assertNotEqual(want.tokens, wanted.tokens)
        usage = self.shows(dice, 'chat', False, *other, most=60, sampled=False)
        self.assertGreater(usage['cached'], 4000)
        self.assertLessEqual(usage['cached'], tokens.index(small))
        # `/v1/responses` keeps the pictures of a conversation too.
        turns, last = [], {}
        for blocks in [small, 'What is it?'], ['And now?', like], ['Again?']:
            turns.append(('user', blocks))
            tokens = talk(self.marks, turns)
            want = Wanted(self.model.says(tokens, 40), 40)
            body = {'input': [{'role': 'user', 'content': content('response', blocks)}], 'max_output_tokens': 40,
                    'temperature': 0, 'reasoning': {'effort': 'none'}, **last}
            one = self.response(Answer('/v1/responses', body).whole(), False)
            text = ''.join(part['text'] for item in one['output'] for part in item['content'])
            self.assertEqual((text, one['usage']['input_tokens']), (want.text, size_of(tokens)))
            last = {'previous_response_id': one['id']}
            if text: turns.append(('assistant', text))
        self.works()
        self.stop()

    def test_pictures_at_once(self):
        """Clients with pictures and without, some of which go away."""
        self.sees(6000)
        self.start()
        dice = random.Random(32)
        known = [self.picture(dice, *sides) for sides in ((39, 42), (39, 42), (40, 44), (60, 70), (84, 96))]
        failures, count = [], [0]

        def client(number):
            dice = random.Random(300 + number)
            for turn in range(6):
                kind, streams = dice.choice(['chat', 'message']), dice.random() < 0.5
                blocks = [words(dice, dice.choice([5, 300, 2500]))]
                for _ in range(dice.choice([0, 1, 1, 2])): blocks += [dice.choice(known), words(dice, dice.choice([3, 1500]))]
                try:
                    path, body, tokens, want = self.request(dice, kind, streams, prompt=[('user', blocks)],
                                                            thinks=dice.random() < 0.3)
                    if dice.random() < 0.2:
                        gone = Answer(path, body)
                        time.sleep(dice.random() * 0.2)
                        gone.leave()
                        continue
                    self.check(self.patient(path, body, f'client {number}, request {turn}'), want, tokens, kind, streams,
                               'thinking' in body or body.get('reasoning_effort') == 'high')
                    count[0] += 1
                except Exception as wrong:
                    failures.append(f'client {number}, {kind}, stream {streams}: {type(wrong).__name__} {wrong}'[:600])

        threads = [threading.Thread(target=client, args=(number,)) for number in range(10)]
        for one in threads: one.start()
        for one in threads: one.join()
        self.assertEqual(failures, [], self.logs())
        self.assertGreater(count[0], 30)
        self.works()
        self.stop()

    def no_picture(self, *blocks, statuses=(400, 400), why=b''):
        """This request is refused, and its client hears why. Both interfaces have a status of their own for a server that
        is busy."""
        for kind, path, status in zip(('chat', 'message'), ('/v1/chat/completions', '/v1/messages'), statuses):
            said = [one if isinstance(one, dict) else content(kind, [one])[0] for one in blocks]
            answer = Answer(path, {'model': 'toy', 'max_tokens': 5, 'messages': [{'role': 'user', 'content': said}]}).whole()
            self.assertEqual(answer.status, status, answer.bytes[:300])
            self.assertIn('error', json.loads(answer.bytes))
            self.assertIn(why, answer.bytes)

    def test_many_pictures(self):
        """The patches of all pictures of a conversation would need too much memory, but the ranks have most of them. So
        nobody reads their files again, and only a request with as many new ones is refused."""
        self.sees(26214)
        self.start()
        dice = random.Random(35)
        # Each needs 3.7 MiB for its patches, and 197 rows.
        all_of = [self.picture(dice, plain=True) for _ in range(75)]
        first = ['Look at these', *all_of[:60]]
        _, _, _, want = self.request(dice, 'chat', False, prompt=[('user', first)], most=30, sampled=False)
        self.shows(dice, 'chat', False, *first, most=30, sampled=False)
        turns = [('user', first), ('assistant', want.text)]
        usage = self.shows(dice, 'chat', True, *all_of[60:], 'And these?', turns=turns, most=30, sampled=False)
        self.assertGreater(usage['cached'], 11000)
        # Nobody reads a file now, and those that the ranks have need nobody.
        reads = self.child(0, 'pictures')
        os.kill(reads, signal.SIGSTOP)
        self.shows(dice, 'message', False, all_of[70], 'and', all_of[3], 'and', all_of[70], most=20)
        os.kill(reads, signal.SIGCONT)
        # 75 new ones need 276 MiB.
        news = [self.picture(dice, plain=True) for _ in range(75)]
        why = b'the pixels of the images in this request need 276 MiB, the server takes 256 MiB at a time'
        self.no_picture(*news, why=why)
        # The others go when these need their memory.
        self.shows(dice, 'chat', False, *news[:40], 'What are they?', most=20)
        self.works()
        self.stop()

    def test_pictures_that_are_refused(self):
        self.sees(600)
        self.start()
        dice = random.Random(33)
        fine, large = self.picture(dice), self.picture(dice, 84, 96)
        text, cut = self.picture(dice), self.picture(dice)
        text.png, cut.png = b'this is no image', cut.png[:len(cut.png) // 2]
        self.no_picture(text, why=b'neither valid PNG nor valid JPEG')
        self.no_picture(fine, 'and', cut, why=b'failed to decode PNG/JPEG pixel data')
        tiny = 'data:image/png;base64,' + base64.b64encode(fine.png[:40]).decode()
        self.no_picture(*[{'type': 'image_url', 'image_url': {'url': tiny}}] * 129, why=b'128')
        self.no_picture({'type': 'image_url', 'image_url': {'url': 'https://example.com/a.png'}})
        # There is memory for 600 rows, and this has 926.
        self.no_picture(large, statuses=(503, 529), why=b'not enough free memory for this request right now')
        self.shows(dice, 'chat', True, fine, 'What is this?')
        self.works()
        self.stop()
        # The same pack without the image model.
        self.album = None
        self.start()
        self.no_picture(fine)
        self.works()
        self.stop()

    def test_the_program_for_pictures(self):
        """It is held while it reads, and then killed. Whoever has no picture notices nothing."""
        self.sees(3000)
        self.start()
        dice = random.Random(34)
        one, other = self.picture(dice), self.picture(dice)
        reads = self.child(0, 'pictures')
        os.kill(reads, signal.SIGSTOP)
        # The first one goes away before its picture is read, and the second one gets its own.
        path, body, _, _ = self.request(dice, 'chat', False, prompt=[('user', [one, 'What is this?'])], most=20)
        gone = Answer(path, body)
        path, body, tokens, want = self.request(dice, 'chat', True, prompt=[('user', [other, 'What is this?'])], most=40)
        waits = Answer(path, body)
        for _ in range(3): self.works()
        gone.leave()
        self.works()
        os.kill(reads, signal.SIGCONT)
        self.check(waits.whole(), want, tokens, 'chat', True)
        # Nobody reads pictures any more. The ranks still have this one.
        os.kill(reads, signal.SIGSTOP)
        self.check(Answer(path, body).whole(), want, tokens, 'chat', True)
        path, body, _, _ = self.request(dice, 'chat', True, prompt=[('user', [self.picture(dice)])], most=20)
        waits = Answer(path, body)
        self.works()
        os.kill(reads, signal.SIGKILL)
        self.assertGreaterEqual(waits.whole().status, 400)
        self.no_picture(one, statuses=(503, 529), why=b'the program that reads images has ended')
        self.works()
        # The keeper looks once a second.
        end = time.time() + SOON
        while 'the program that reads images ended with 137' not in self.log(0):
            self.assertLess(time.time(), end, self.logs())
            time.sleep(0.1)
        self.stop()

    def test_rows_without_numbers(self):
        self.start(bad=40)
        dice, ends = random.Random(6), {'well': 0, 'badly': 0}
        for _ in range(30):
            streams = dice.random() < 0.5
            path, body, tokens, want = self.request(dice, 'text', streams, most=40)
            answer = Answer(path, body).whole()
            fails = answer.status != 200 or streams and any(name == 'error' for name, _ in answer.events())
            ends['badly' if fails else 'well'] += 1
            if not fails: self.check(answer, want, tokens, 'text', streams)
        self.assertGreater(ends['well'], 0, ends)
        self.assertGreater(ends['badly'], 0, ends)
        self.stop()

    def test_an_idle_engine(self):
        self.start()
        self.works()
        time.sleep(40)
        self.works()
        for rank in range(4): self.assertTrue(runs(self.keeper(rank)), self.logs())
        self.stop()

    def open_ones(self, limit=SOON):
        """Requests that would run for a long time: streams, one without a stream, and one that waits, since the others
        have nearly all pages. With each comes the text that it would get, or nothing for the one that waits."""
        dice, found = random.Random(7), []
        for kind, streams in ('text', True), ('chat', True), ('text', False), ('chat', True), ('message', True):
            path, body, tokens, _ = self.request(dice, kind, streams, prompt=words(dice, 30), most=90, sampled=False)
            body['max_tokens'] = 90000
            text = None
            if kind != 'message':
                body['ignore_eos'] = True
                text = text_of(self.model.says(tokens, 90000, body['seed'], stop=1 << 31))
            found.append((kind, streams, Answer(path, body, limit=limit), text))
            if text and streams: found[-1][2].until(20)
        # Rank 0 reads its clients in turn. When it has answered a later one, it has read all of these.
        self.numbers()
        return found

    def hear_of_the_end(self, found):
        """Each client hears that this isn't all. What it got until then is right."""
        for number, (kind, streams, answer, text) in enumerate(found):
            with self.subTest(client=number, kind=kind, streams=streams):
                answer.whole()
                if answer.status != 200 or not streams:
                    self.assertEqual(answer.status, 500, answer.bytes[:300])
                    self.assertIn('error', json.loads(answer.bytes))
                    self.assertFalse(text and streams, 'a stream that ran got a new status')
                    continue
                events = answer.events()
                self.assertEqual(events[-1][0], 'error', events[-2:])
                if text is None: continue
                parts = [data['choices'][0] for name, data in events if name != 'error' and data.get('choices')]
                said = ''.join(part['text'] if kind == 'text' else part['delta'].get('content') or '' for part in parts)
                self.assertTrue(said)
                self.assertTrue(text.startswith(said))
                self.assertEqual([part['finish_reason'] for part in parts if part['finish_reason']], [])

    def test_stops_while_requests_are_open(self):
        self.start()
        found = self.open_ones()
        self.stop()
        self.hear_of_the_end(found)

    def fails_together(self, seconds):
        """After a rank is gone, all others end soon and don't say that all is well."""
        for rank in range(4): self.ends(self.keeper(rank), seconds)
        for rank in range(4): self.assertNotIn('the mover ended with 0, the engine with 0', self.log(rank))
        status, said = self.call('stop.sh')
        self.assertEqual(status, 0, said)
        self.nothing_runs()

    def test_a_mover_that_is_killed(self):
        for rank in 0, 2:
            with self.subTest(rank=rank):
                self.start()
                found = self.open_ones()
                os.kill(self.child(rank, 'mover'), signal.SIGKILL)
                self.fails_together(40)
                self.hear_of_the_end(found)

    def test_a_mover_that_is_killed_while_a_request_is_read(self):
        """The engine doesn't have such a request yet, but its client waits for an answer too."""
        self.start()
        # Only one thread reads requests of this size, so the others wait for the first one.
        answers = [Answer('/v1/chat/completions', self.huge(), limit=300 * SLOWER) for _ in range(4)]
        time.sleep(0.3 * SLOWER)
        os.kill(self.child(0, 'mover'), signal.SIGKILL)
        self.fails_together(40)
        for answer in answers:
            answer.whole()
            # Those that were read in time have too many tokens.
            self.assertIn(answer.status, (400, 500), answer.bytes[:300])
            self.assertIn('error', json.loads(answer.bytes))
        self.assertIn(500, [answer.status for answer in answers])

    def test_a_mover_that_hangs(self):
        self.start()
        found = self.open_ones(limit=200 * SLOWER)
        os.kill(self.child(2, 'mover'), signal.SIGSTOP)
        self.fails_together(150)
        self.hear_of_the_end(found)

    def test_a_mover_that_never_loads(self):
        (self.home(2) / 'silent').touch()
        for rank in range(4):
            (self.home(rank) / 'models' / 'ds41-pack-tp4' / f'rank{rank}.ds41').write_text('toy 99 639 9999 0 1\n')
        status, said = self.call('start.sh', DS41_HEALTH_TIMEOUT=str(25 * SLOWER),
                                 DS41_STOP_TIMEOUT=str(5 * SLOWER))
        self.assertEqual(status, 1, said)
        self.assertIn('is stopped again', said)
        self.nothing_runs()


def words(dice, count):
    """A text of so many letters."""
    out = ''
    while len(out) < count: out += dice.choice(['the ', 'cat ', 'sat, ', 'über ', 'zu ', '42 ', 'no.\n', '∀x ', 'and '])
    return out[:count].strip() or 'a'


if __name__ == '__main__':
    if len(sys.argv) < 2: sys.exit(__doc__)
    ENGINE = Path(sys.argv.pop(1)).resolve()
    if 'TALK' in os.environ: faulthandler.dump_traceback_later(240, repeat=True)
    done = unittest.main(exit=False).result
    # A count alone hides which ones they were.
    for test, why in done.skipped: print(f'left out: {test.id().split(".")[-1]}: {why}', file=sys.stderr)
    sys.exit(not done.wasSuccessful())
