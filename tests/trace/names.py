"""Lists the buffers, streams and events of ds41-fast's runtime for original.cu: names.py HEADER > names.inc

Each member of `Ds41Tp4Runtime` and `Ds41KvPool` that holds one gives its name, so that a trace shows `d_h4_a` and
not an address.
"""
import re, sys

text = open(sys.argv[1]).read()
for kind, variable in ('Ds41KvPool', 'pool'), ('Ds41Tp4Runtime', 'rt'):
    body = re.search(rf'^class {kind} \{{.*?^\}};', text, re.M | re.S).group(0)
    body = re.sub(r'//[^\n]*', '', body)
    seen = set()
    def show(call, name, array):
        if name in seen or not name.endswith('_'): return
        seen.add(name)
        short = name.rstrip('_')
        if array: print(f'for (size_t i = 0; i < {variable}.{name}.size(); ++i) '
                        f'{call}({variable}.{name}[i], strdup(("{short}[" + std::to_string(i) + "]").c_str()));')
        else: print(f'{call}({variable}.{name}, "{short}");')
    one = r'([\w:]+)\s*(\*?)'
    member = rf'^\s+(?:std::array<\s*{one}\s*,[^;{{}}()]*>|(?:const )?{one})\s*(\w+)\s*(?:=[^;()]*|\{{[^;()]*\}})?;'
    for m in re.finditer(member, body, re.M):
        kind_, star, name = m[1] or m[3], m[2] or m[4], m[5]
        call = None
        if star and re.match('[dh]_', name): call = 'trace_name'
        elif not star: call = {'cudaEvent_t': 'trace_name_event', 'cudaStream_t': 'trace_name_stream'}.get(kind_)
        if call: show(call, name, bool(m[1]))
