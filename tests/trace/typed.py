"""Builds a program that names the typed launch of each kernel: typed.py [CRATE...]

It runs in the container that builds the mover: `mv.sh TREE LANE run python3 /src/tests/trace/typed.py`. The mover's own
build only looks at the launches that it has. Here the compiler has to accept a launch of every kernel of every crate,
by its field in the crate's `Programs`. So this finds

- a kernel whose module isn't in `programs!`, or that has no launch, since a macro made it where `cuda_module` doesn't
  see it;
- a kernel without a launch contract, or whose arguments don't fit it: for a domain of two dimensions each
  `DisjointSlice` needs an index space of two;
- names that two crates both have. The mover can't be linked with both.

`launchable.py` looks for the same in the source, without a compiler, and doesn't see through every macro. This reads
what the macros have made of the source.
"""
import collections, os, pathlib, re, shutil, subprocess, sys

ROOT = pathlib.Path(__file__).parents[2]
HERE = ROOT / 'mover/target/typed'
MADE = r'cuda_oxide_codegen_v\d+_cuda_oxide_(kernel|device)_[0-9a-f]+_(\w+)'

def cargo(*arguments):
    # `-Zunpretty` needs a compiler that takes unstable options.
    return subprocess.run(['cargo', '+1.99.1', *arguments], cwd=HERE, capture_output=True, text=True,
                          env=os.environ | {'RUSTC_BOOTSTRAP': '1', 'CARGO_TARGET_DIR': str(HERE / 'target')})

def package_of(crate): return 'ds41-' + crate.replace('_', '-')

def package(crates):
    (HERE / 'src').mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / 'mover/Cargo.lock', HERE)
    needs = ''.join(f'{package_of(crate)} = {{ path = "{ROOT}/kernels/{crate}" }}\n' for crate in crates)
    (HERE / 'Cargo.toml').write_text(
        f'[package]\nname = "typed"\nversion = "0.1.0"\nedition = "2024"\n\n[workspace]\n\n[dependencies]\n{needs}')
    (HERE / 'src/lib.rs').write_text('')

def parts(text):
    """The kernels, the launches with how many arguments they take and whether they are `unsafe`, the fields of
    `Programs`, and the names that the linker sees as they are."""
    kernels, methods, fields, names, inside = {}, {}, {}, [], []
    lines, loaded, plain, at = text.split('\n'), False, False, 0
    while at < len(lines):
        line = lines[at]; at += 1; bare = line.strip(); deep = len(line) - len(line.lstrip())
        # The compiler indents what it prints, so a module ends with the brace below its first letter.
        if inside and bare == '}' and deep == inside[-1][0]: inside.pop()
        elif m := re.fullmatch(r'(?:pub(?:\([^)]*\))? )?mod (\w+) \{', bare): inside.append((deep, m[1]))
        elif re.match(r'(unsafe )?impl\b', bare): loaded = re.match(r'impl LoadedModule \{', bare)
        module = '::'.join(name for _, name in inside)
        if '#[unsafe(no_mangle)]' in bare: plain = True
        if m := re.match(rf'(?:pub(?:\([^)]*\))? )?(?:unsafe )?(?:extern "C" )?fn {MADE}\b', bare):
            if plain: names.append((m[1], m[2]))
            if m[1] == 'kernel': kernels[m[2]] = module
            plain = False
        elif loaded and (m := re.match(r'pub (unsafe )?fn (\w+)\(&self,?', bare)):
            head = bare[m.end():]
            while ' ->' not in f' {head}' and at < len(lines): head += ' ' + lines[at].strip(); at += 1
            methods[module, m[2]] = len(re.findall(r'(?<!:):(?!:)', head.split('->')[0])), bool(m[1])
        elif m := re.match(r'pub (\w+): ((?:\w+::)+)LoadedModule,', bare):
            fields[m[2].rstrip(':').removeprefix('crate::')] = m[1]
    return kernels, methods, fields, names

def main():
    crates = sorted(path.parent.name for path in ROOT.glob('kernels/*/Cargo.toml')
                    if 'programs! {' in (path.parent / 'src/lib.rs').read_text() and path.parent.name != 'common')
    crates = [crate for crate in crates if crate in sys.argv[1:] or not sys.argv[1:]]
    package(crates)
    bad, unsafe, all_of, owners = [], [], 0, collections.defaultdict(list)
    program = '//! Made by tests/trace/typed.py.\n'
    for crate in crates:
        made = cargo('rustc', '-q', '-p', package_of(crate), '--lib', '--profile', 'check', '--', '-Zunpretty=expanded')
        if made.returncode: sys.exit(f'{crate} does not compile:\n{made.stderr[-3000:]}')
        kernels, methods, fields, names = parts(made.stdout)
        if not kernels or not fields: sys.exit(f'{crate}: {len(kernels)} kernels and {len(fields)} modules found')
        for name in names: owners[name].append(crate)
        program += f'\npub fn {crate}(it: &ds41_{crate}::Programs) {{\n'
        for kernel, module in sorted(kernels.items()):
            field, (takes, risky) = fields.get(module), methods.get((module, kernel), (0, False))
            if not field: bad.append(f"{crate}: {kernel} is in `{module}`, which `programs!` doesn't have")
            elif not takes or (module, f'prepare_{kernel}') not in methods:
                bad.append(f'{crate}: {kernel} has no launch')
            else:
                given = ', '.join(f'a{n}' for n in range(takes))
                call = f'it.{field}.{kernel}({given})'
                if risky: unsafe.append(kernel); call = f'unsafe {{ {call} }}'
                program += f'    let _ = |shape| it.{field}.prepare_{kernel}(shape);\n    let _ = |{given}| {call};\n'
                all_of += 1
        program += '}\n'
        print(f'{crate}: {len(kernels)} kernels in {len(fields)} modules', flush=True)
    for (kind, name), both in sorted(owners.items()):
        if len(both) > 1: bad.append(f'{name} is a {kind} function of {" and ".join(both)}')
    (HERE / 'src/lib.rs').write_text(program)
    built = cargo('check', '-q', '--message-format', 'short')
    if built.returncode:
        errors = [line for line in built.stderr.split('\n') if 'error' in line]
        errors = [line for line in errors if 'could not compile' not in line] or [built.stderr[-1000:]]
        for line in errors:
            at = re.match(r'src/lib\.rs:(\d+):', line)
            bad.append((program.split('\n')[int(at[1]) - 1].strip() + '  ' if at else '') + line[:300])
    if unsafe: print('launched with `unsafe`, for what no contract can check:', ', '.join(unsafe))
    for line in bad: print(line)
    result = 'FAIL' if bad else 'PASS'
    print(f'{result}: {all_of} kernels of {len(crates)} crates have a typed launch, {len(bad)} problems')
    sys.exit(bool(bad))

main()
