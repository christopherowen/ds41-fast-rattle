#!/usr/bin/env python3
"""How long another client's stream stands still while a small request goes on from a long conversation.

    tests/gaps.py ENGINE TOKENIZER TEXT [TOKENS...]

It starts the whole engine with stand-ins for the GPUs, as `tests/whole.py` does, and with DeepSeek's tokenizer.
For each size it stores a conversation of so many tokens, cut from the file TEXT. Then one client has a stream, and
another one sends requests of a few words that go on from it, one after the other. The largest time between two pieces
of the stream counts, from when such a request is sent until its answer is there, and before that for as long without
one.

The stand-ins compute almost nothing, so what is left is the engine's own time, and that of a busy computer. The times
of rank 0 alone say which it is: how long it had a processor in that time, and how long it waited for one.
"""
import json
import statistics
import sys
import threading
import time
from pathlib import Path

import whole

TIMES = 15


class Stream(threading.Thread):
    """A client that gets tokens all the time, and notes when."""

    def __init__(self):
        super().__init__(daemon=True)
        body = {'messages': [{'role': 'user', 'content': 'Go on.'}], 'stream': True, 'max_tokens': 90000,
                'ignore_eos': True}
        self.answer, self.at, self.over = whole.Answer('/v1/chat/completions', body), [], False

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


def items(text, letters):
    """A conversation with a coding agent: a question, five calls with their answers, and a message of the model."""
    out, at, made = [], 0, 0

    def cut(most):
        nonlocal at, made
        part = (text + text)[at % len(text):][:most]
        at, made = at + most, made + most
        return part
    while made < letters:
        out.append({'role': 'user', 'content': cut(400)})
        for nth in range(5 if letters > 9000 else 1):
            name = f'call_{len(out)}'
            out.append({'type': 'function_call', 'call_id': name, 'name': 'read',
                        'arguments': json.dumps({'path': cut(60)})})
            out.append({'type': 'function_call_output', 'call_id': name, 'output': cut(2500)})
        out.append({'role': 'assistant', 'content': cut(900)})
    return out


def used(pid):
    """How long a process with one thread has run, and has waited for a processor, in milliseconds."""
    ran, waited, _ = Path(f'/proc/{pid}/schedstat').read_text().split()
    return int(ran) / 1e6, int(waited) / 1e6


def ask(**body):
    return whole.Answer('/v1/responses', {'max_output_tokens': 2, **body}, limit=600).json()


class Gaps(whole.Whole):
    def test_gaps(self):
        text = Path(TEXT).read_text()
        self.start(**{'DS41_TOKENIZER': TOKENIZER, 'DS41_MAX_MODEL_LEN': '200000', 'DS41_KV_TOKENS': '900000'})
        rank = self.child(0, 'engine')
        self.assertEqual(len(list(Path(f'/proc/{rank}/task').iterdir())), 1)
        print('Milliseconds: the middle one and the largest of', TIMES)
        for tokens in SIZES:
            # Of this text a token has about three and a half letters.
            first = ask(input=items(text, tokens * 7 // 2))
            stream = Stream()
            stream.start()
            time.sleep(2)
            quiet, gaps, takes, cached, sizes, ran, waited = [], [], [], [], [], [], []
            for _ in range(TIMES):
                before, began = used(rank), time.monotonic()
                next_one = ask(input='Please go on with that.', previous_response_id=first['id'])
                done, after = time.monotonic(), used(rank)
                ran.append(after[0] - before[0])
                waited.append(after[1] - before[1])
                time.sleep(0.2)
                gaps.append(stream.gap(began, done))
                takes.append((done - began) * 1e3)
                sizes.append(next_one['usage']['input_tokens'])
                cached.append(next_one['usage']['input_tokens_details']['cached_tokens'])
                time.sleep(takes[-1] / 1e3 + 0.2)
                quiet.append(stream.gap(done + 0.2, done + 0.2 + takes[-1] / 1e3))
            count = len(stream.at)
            stream.over = True
            stream.join(20)
            of = lambda all_of: f'{statistics.median(all_of):.1f} ({max(all_of):.1f})'
            print(f'{sizes[0]} tokens, {cached[-1]} of them there already: the stream stands still for {of(gaps)}, '
                  f'without such a request {of(quiet)}. The request takes {of(takes)}. Rank 0 runs for {of(ran)} '
                  f'of that, and waits for a processor for {of(waited)}. The stream had {count} pieces',
                  flush=True)
        self.stop()


if __name__ == '__main__':
    whole.ENGINE, TOKENIZER, TEXT = Path(sys.argv[1]).resolve(), str(Path(sys.argv[2]).resolve()), sys.argv[3]
    SIZES = [int(one) for one in sys.argv[4:]] or [1000, 30000, 128000]
    result = whole.unittest.TextTestRunner().run(whole.unittest.TestSuite([Gaps('test_gaps')]))
    sys.exit(not result.wasSuccessful())
