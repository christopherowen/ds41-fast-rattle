#!/usr/bin/env python3
"""costs.py STALL_RUN TOKENIZER REQUEST...: how much CPU time and memory `stall_run` needs for requests in files, for example on
a Spark. tests/stall_diff.rs writes such files (WRITE).

Each line has the seconds up to the end of four steps: HTTP, JSON, the prompt's text, and its tokens as far as there is
room for 1,048,576. They are the least of TIMES (3) times. Then come the most memory in MB, in all, of which so many were
the program's own before, how many tokens there are, and the start of a checksum of the answer. DATA=600 allows the program so many MiB
of private memory (`ulimit -d`), and then it starts anew for each request."""
import hashlib, os, resource, struct, subprocess, sys, time

LIMIT, TIMES, ROOM = int(os.environ.get('DATA', 0)) << 20, int(os.environ.get('TIMES', 3)), 1 << 20


class Program:
    def __init__(self, path, tokenizer):
        limited = lambda: resource.setrlimit(resource.RLIMIT_DATA, (LIMIT, LIMIT))
        self.child = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      preexec_fn=limited if LIMIT else None)
        before = time.time()
        self.put(struct.pack('<I', len(tokenizer)) + tokenizer)
        assert self.number() == 0
        self.loading = self.used(), time.time() - before

    def put(self, data):
        self.child.stdin.write(data)
        self.child.stdin.flush()

    def exactly(self, count):
        data = self.child.stdout.read(count)
        if len(data) < count:
            raise EOFError
        return data

    def number(self):
        return struct.unpack('<I', self.exactly(4))[0]

    def used(self):
        """The first number of schedstat is the nanoseconds on a processor."""
        with open(f'/proc/{self.child.pid}/schedstat') as file:
            return int(file.read().split()[0]) / 1e9

    def memory(self, name):
        with open(f'/proc/{self.child.pid}/status') as file:
            return next(int(line.split()[1]) / 1024 for line in file if line.startswith(name + ':'))

    def ask(self, way, request):
        before = self.used()
        self.put(struct.pack('<4I', way, 65536, ROOM, len(request)) + request)
        code = self.number()
        answer = self.exactly(self.number())
        return self.used() - before, code, answer


def main():
    program, tokenizer, *requests = sys.argv[1:]
    with open(tokenizer, 'rb') as file:
        tokenizer = file.read()
    running = Program(program, tokenizer)
    print('the tokenizer: %.2f s, %.2f by the clock, %.0f MB' % (*running.loading, running.memory('VmRSS')), flush=True)
    for path in requests:
        with open(path, 'rb') as file:
            request = file.read()
        try:
            open(f'/proc/{running.child.pid}/clear_refs', 'w').write('5')
            before, times = running.memory('VmRSS'), []
            for way in 1, 2, 3, 4:
                found = [running.ask(way, request) for _ in range(TIMES)]
                times.append(min(one[0] for one in found))
            _, code, answer = found[0]
            print('%s: %d bytes, %s s, %.0f MB, before %.0f, %s, %s' % (
                os.path.basename(path), len(request), ' '.join('%.3f' % one for one in times), running.memory('VmHWM'), before,
                f'{len(answer) // 4} tokens' if code == 1 else f'answer {code}', hashlib.sha256(answer).hexdigest()[:12]), flush=True)
        except (EOFError, BrokenPipeError):
            print('%s: %d bytes, the program ended with %d' % (os.path.basename(path), len(request), running.child.wait()), flush=True)
            running = Program(program, tokenizer)
            continue
        if LIMIT:
            running.child.kill()
            running = Program(program, tokenizer)
    running.child.kill()


main()
