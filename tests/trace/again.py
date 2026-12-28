"""Checks in the trace of the mover that nothing runs for rows that aren't there: again.py RUST_TRACE, with `{rank}` in
its name.

Rows of the last pass, or the last ones of slots, can draw again with masks or be weighed. `compare.py` compares what runs
for them (`again_*` and `logits_*`). In `again_too_far` the mover has to refuse such orders, and that has to come first.
"""
import sys
import compare, ranks

def main():
    ranks.each()
    trace = compare.phases(sys.argv[1])
    runs = trace.get('again_too_far', ['there is no such phase'])
    for each in runs[:9]: print(f'again_too_far: {each}')
    ranks.end(runs, 'and nothing runs for rows that are not there')

if __name__ == '__main__': main()
