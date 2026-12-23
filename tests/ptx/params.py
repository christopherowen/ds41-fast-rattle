"""Prints a kernel's parameters: params.py runtime|engine|vision|glp|rust:CRATE NAME..."""
import os, sys, ptx
where = sys.argv[1]; m = ptx.Module(f'{os.environ["RUST"]}/{where[5:]}/ds41_{where[5:]}.ptx' if where.startswith('rust:') else f'{os.environ["CPP"]}/{where}.ptx')
for name in sys.argv[2:]:
    try: print(name, ptx.text(ptx.LIB.px_params(m.handle, m.kernel(name))).split('\n')[0]); print('   ', ' '.join(f'{size}{"p" if p else ""}' + (f'/{al}' if al else '') for _, _, size, p, al in m.params(name)))
    except ptx.Wrong as e: print(name, 'WRONG', e)
