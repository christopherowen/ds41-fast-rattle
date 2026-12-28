#!/usr/bin/env python3
"""compare_all.py DS41 BIN [--more N] [--seed N] [--jobs N] [NAME...]: runs all comparisons with the original, or those named.

DS41 is a checkout of ds41-fast at the commit in upstreams.json, and BIN is the folder of the built programs, bazel-bin.
Build them first: `bazel build //tests/... //wire/check //passes`, and `cargo build --release` in `mover-kinds` for `sort`.
It needs g++, gcc, rustc and python3, and nvcc for two comparisons with the page pool, which it calls skipped if there is
none. `recall` and `shelf` write 100 MB into /dev/shm, of which Docker gives only 64 (`--shm-size 2g`). `--more 10` asks ten
times as much.

Each line has the first part of the SHA-256 of the program that was compared, so that nobody takes the result for one of
another build. A comparison that ends with an error, or that can't be built, makes this one end with 1.
"""
import argparse, concurrent.futures, hashlib, os, pathlib, re, shutil, subprocess, sys, tempfile, time

HERE = pathlib.Path(__file__).resolve().parent
# Name: how it is built, how much it is asked, and the program if it isn't NAME_run. `include` and `src` are folders of DS41.
CPP = {
    'begin': ('17', ['include'], 2000, None), 'cut': ('17', ['include'], 20000, None), 'engram': ('20', ['.', 'include'], 400, None),
    'order': ('17', ['include'], 20000, None), 'passes': ('17', ['include'], 20000, 'passes/passes'),
    'prefix': ('20', ['include'], 100000, 'tests/gallery_run/gallery_run'), 'reads': ('20', ['include'], 20000, None),
    'recall': ('17', ['include'], 1000, None), 'resume': ('17', ['include'], 100000, None), 'rounds': ('20', ['.', 'include'], 2000, None),
    'shelf': ('17', ['include'], 200, None), 'slabs': ('17', ['include'], 20000, None), 'store': ('17', ['include'], 20000, None),
    'wire': ('20', ['include', 'src'], 100000, 'wire/check/check'), 'images': ('20', ['include'], 20000, None),
    'copies': ('17', ['include'], 1000, None), 'shares': ('17', ['include'], 20000, None), 'chances': ('17', ['include'], 200000, None),
    'habits': ('17', ['include'], 100000, None), 'drafts': ('17', ['include'], 50, None), 'misses': ('17', ['include'], 50000, None),
    'kinds': ('20', ['include'], 5000, None), 'sort': ('20', ['include'], 300, None),
    'alone': ('17', ['include'], 100000, None), 'guesses': ('17', ['include'], 50, None),
    'guess': ('17', ['include'], 200, None), 'branch': ('17', ['include'], 20000, None),
    'sieve': ('17', ['include'], 20000, None), 'tree': ('17', ['include'], 200000, None),
    'earns': ('17', ['include'], 20000, None), 'edits': ('17', ['include'], 200, None),
}
CHECKS = {'crew': (['include'], ['2000']), 'links': (['include', 'src'], ['144']), 'serve': ([], ['3000']), 'drive': ([], ['20', '40'])}
CU = {'admit': 20000, 'slots': 20000}
# In these the original's parts stand in lines `//! original`, `//@`, or it is linked, or the comparison goes to its end.
NAMED = {'ask': 5000, 'decimal': 20000, 'http': 5000, 'http_answers': 5000, 'json': 20000, 'lists': 500, 'numbers': 200, 'talk': 2000}
PUT = {'answers': 2000, 'calls': 5000, 'gauges': 2000, 'pace': 1000, 'replies': 300, 'together': 20000}
LINKED = {'chat': 2000, 'digest': 20000, 'tokens': 1000}
ENDS = {'desk': 2000, 'intake': 10000, 'job': 2000, 'respond': 2000, 'responses': 5000, 'talks': 2000}
# These only measure times, and need DeepSeek's tokenizer.json: the first lines of the file say how. They are never run here.
MEASURES = {'stall'}
OTHERS = {'follow': 240, 'masks': 1, 'schema': 5000, 'gallery': 200, 'pictures': 2000, 'stops': 5000}
# The items of main.rs that `stops` is compared with.
STOPS = ('struct GenerationResult', 'fn accumulate_step_tokens', 'struct ReasoningTokens', 'impl ReasoningTokens',
         'fn decode_step_with_stop_filter', 'fn run_stream_to_completion_with_stops_and_pending')


def build_and_run(name, ds41, programs, more, seed, made):
    """The program that is compared, and the commands, of which the last one compares."""
    front, tests = ds41 / 'front/src', HERE
    of = 'desk' if name == 'talks' else name
    program = str(programs / f'tests/{of}_run/{of}_run')
    count = lambda n: str(n * more)
    rustc = lambda *a, year='2021': ['rustc', '--edition', year, '-O', '-A', 'warnings', *map(str, a)]
    if name == 'follow':
        return program, [['bash', f'{tests}/committed/diff', str(ds41), program]]
    if name == 'masks':
        return program, [['bash', f'{tests}/sampled/diff', str(ds41), program]]
    if name in CPP:
        year, folders, asked, other = CPP[name]
        program = str(programs / other) if other else program
        steps, extra = [], []
        if name == 'begin':
            steps.append(['bash', f'{tests}/begin_parts.sh', str(ds41), str(made / 'parts')]); extra = [f'-I{made}/parts']
        if name == 'kinds':
            steps.append(['sh', f'{tests}/kinds_parts.sh', str(ds41), str(made / 'parts')]); extra = [f'-I{made}/parts']
        # The sorter is a part of the mover, which has no program that bazel builds.
        if name == 'sort': program = str(HERE.parent / 'mover-kinds/target/release/sort_table')
        if name == 'images':
            steps.append(['gcc', '-std=c11', '-O2', '-w', '-c', f'{ds41}/front/img/decode.c', '-o', f'{made}/decode.o'])
            extra = [f'{made}/decode.o']
        if name == 'sieve':
            steps.append(rustc(tests / 'weighed.rs', '-o', 'weighed', year='2024'))
        steps.append(['g++', f'-std=c++{year}', '-O2', '-w', '-pthread', *(f'-I{ds41 / f}' for f in folders), f'{tests}/{name}_diff.cpp',
                      *extra, '-o', f'{made}/diff'])
        steps.append([f'{made}/diff', count(asked), seed, *(['100'] if name == 'images' else []), program])
        return program, steps
    if name in CHECKS:
        folders, asked = CHECKS[name]
        # The schedule in which nobody got a token any more, since slabs got memory and lost it for ever, and two in
        # which a slab lost its memory although a page of it was still to be copied.
        fixed = ['1000487', '2002553', '2003334'] if name == 'drive' else []
        once = [[f'{made}/diff', '1', '40', schedule, program] for schedule in fixed]
        return program, [['g++', '-std=c++17', '-O2', '-w', '-pthread', *(f'-I{ds41 / f}' for f in folders), f'{tests}/{name}_check.cpp', '-o',
                          f'{made}/diff'], *once, [f'{made}/diff', count(int(asked[0])), *asked[1:], seed, program]]
    if name in CU:
        parts = [['bash', f'{tests}/admission_parts.sh', str(ds41), f'{made}/parts']] if name == 'admit' else []
        return program, parts + [
            ['nvcc', '-std=c++17', '-O1', '-w', '-c', f'-I{made}/parts', f'-I{ds41}/include', f'-I{ds41}/src', f'{tests}/{name}_diff.cu', '-o',
             f'{made}/diff.o'], ['g++', '-std=c++17', '-O1', f'{made}/diff.o', f'{tests}/fake_cuda.cpp', '-ldl', '-o', f'{made}/diff'],
            ['env', 'DS41_KV_VMM=0', f'{made}/diff', count(CU[name]), seed, program]]
    if name in NAMED:
        if name == 'numbers': program = str(programs / 'tests/talk_run/talk_run')
        return program, [['bash', f'{tests}/rust_diff.sh', str(front), name, program, seed, count(NAMED[name])]]
    if name in PUT:
        os.symlink(front, made / 'original')
        put = f'python3 {tests}/put_original.py {tests}/{name}_diff.rs {front} > diff.rs'
        return program, [['bash', '-c', put], rustc('diff.rs', '-o', 'diff'), ['./diff', count(PUT[name]), seed, program]]
    if name in LINKED:
        root = front / 'sha256.rs'
        if name != 'digest':
            for file in ('tokenizer1214.rs', 'encoding1214.rs', 'dsml_parser.rs'): shutil.copy(front / file, made)
            root = shutil.copy(tests / 'original1214.rs', made)
        return program, [rustc('--crate-type', 'lib', '--crate-name', 'original', root), rustc('--extern', 'original=liboriginal.rlib',
                         tests / f'{name}_diff.rs', '-o', 'diff'), ['./diff', count(LINKED[name]), seed, program]]
    if name in ENDS:
        # Its own tests read ../testdata and ../../include.
        src = made / 'front/src'; src.mkdir(parents=True)
        os.symlink(front.parent / 'testdata', made / 'front/testdata'); os.symlink(ds41 / 'include', made / 'include')
        for file in front.iterdir():
            if file.is_file(): shutil.copy(file, src)
        # These go to the end of responses.rs, and the others to that of main.rs.
        (src / 'diff.rs').write_text((front / 'main.rs').read_text() + (tests / 'requests.rs').read_text())
        to = 'responses.rs' if name in ('respond', 'responses', 'talks') else 'diff.rs'
        with open(src / to, 'a') as end: end.write((tests / f'{name}_diff.rs').read_text())
        # `responses` has its own pictures in place of the original's decoder.
        decoder = name != 'responses'
        return program, [['gcc', '-std=c11', '-O2', '-w', '-c', f'{ds41}/front/img/decode.c', '-o', 'decode.o']] * decoder + [
                         rustc('--test', 'front/src/diff.rs', *['-C', 'link-arg=decode.o'] * decoder, '-o', 'diff'),
                         ['env', f'COUNT={count(ENDS[name])}', f'SEED={seed}', f'PROGRAM={program}', './diff', 'compares', '--nocapture']]
    if name == 'schema':
        for file in (front / 'json_schema.rs', tests / 'schema_diff.rs'): shutil.copy(file, made)
        return program, [rustc('schema_diff.rs', '-o', 'diff'), ['./diff', count(OTHERS[name]), seed, program]]
    if name == 'stops':
        os.symlink(front, made / 'original'); shutil.copy(tests / 'stops_diff.rs', made)
        main = (front / 'main.rs').read_text()
        parts = [re.findall(rf'^{re.escape(item)}.*?^}}\n', main, re.M | re.S) for item in STOPS]
        if any(len(part) != 1 for part in parts): sys.exit(f'main.rs has not one each of {STOPS}')
        (made / 'parts.rs').write_text(''.join(part for [part] in parts))
        return program, [rustc('stops_diff.rs', '-o', 'diff'), ['./diff', count(OTHERS[name]), seed, program]]
    if name == 'gallery':
        return program, [['bash', f'{tests}/gallery_diff.sh', str(front.parent), program, seed, count(OTHERS[name])]]
    return str(HERE.parent / 'pictures/target/release/pictures'), [
        ['bash', f'{tests}/pictures_diff.sh', str(front.parent), 'diff', seed, count(OTHERS[name])]]


def compare(name, options):
    if name in CU and not shutil.which('nvcc'): return name, 'skipped', '', 0, 'no nvcc'
    with tempfile.TemporaryDirectory() as folder:
        made, start, text = pathlib.Path(folder), time.time(), ''
        program, steps = build_and_run(name, options.ds41.resolve(), options.bin.resolve(), options.more, str(options.seed), made)
        if name != 'pictures' and not os.path.exists(program): return name, 'FAILED', '', 0, f'no program {program}'
        for step in steps:
            done = subprocess.run(step, cwd=made, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            text = done.stdout.decode(errors='replace').strip()
            if done.returncode: break
        sha = hashlib.sha256(open(program, 'rb').read()).hexdigest()[:12] if os.path.exists(program) else ''
        if options.texts: (options.texts / f'{name}.txt').write_text(text)
        lines = [line for line in text.split('\n') if line.strip()]
        return name, 'FAILED' if done.returncode else 'ok', sha, time.time() - start, '\n    '.join(lines[-(12 if done.returncode else 3):])


def main():
    ask = argparse.ArgumentParser(usage=__doc__)
    ask.add_argument('ds41', type=pathlib.Path); ask.add_argument('bin', type=pathlib.Path); ask.add_argument('names', nargs='*')
    ask.add_argument('--more', type=int, default=1); ask.add_argument('--seed', type=int, default=1); ask.add_argument('--jobs', type=int, default=2)
    ask.add_argument('--texts', type=pathlib.Path)  # a folder for all that each comparison says
    options = ask.parse_intermixed_args()  # names may come after the options
    known = [*CPP, *CHECKS, *CU, *NAMED, *PUT, *LINKED, *ENDS, *OTHERS]
    # Each comparison has to be in one of the lists.
    files = {p.name.rsplit('_', 1)[0] for end in ('diff.cpp', 'check.cpp', 'diff.cu', 'diff.rs') for p in HERE.glob(f'*_{end}')}
    listed = {*known, *MEASURES} - {'masks'}  # that one is in the folder `sampled`
    if files != listed: sys.exit(f'not in the lists: {sorted(files - listed)}, without a file: {sorted(listed - files)}')
    if unknown := set(options.names) - set(known): sys.exit(f'no comparisons: {sorted(unknown)}')
    states = []
    with concurrent.futures.ThreadPoolExecutor(options.jobs) as pool:
        for run in concurrent.futures.as_completed([pool.submit(compare, name, options) for name in options.names or known]):
            name, state, sha, seconds, text = run.result(); states.append((state, name))
            print(f'{state:7} {name:13} {sha:12} {seconds:5.0f} s  {text}', flush=True)
    for state in ('ok', 'skipped', 'FAILED'): print(f'{state}: {sum(s == state for s, _ in states)}', *sorted(n for s, n in states if s == state and s != 'ok'))
    sys.exit(any(state == 'FAILED' for state, _ in states))


main()
