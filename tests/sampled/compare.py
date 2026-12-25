"""Compare a masks_run test executable with outputs produced by the pinned C++ code."""
import struct, subprocess as sp, sys
if not __debug__:raise RuntimeError()
questions,answers=bytearray(),bytearray()
for line in sys.stdin:
    old,active,injected,c,ok,fault,blame,suspect,bits,hook,seed,n=map(int,line.split())
    questions.extend(struct.pack('<IIIIQ',2,old,active,injected,bits))
    answers.extend(struct.pack('<III',c,fault,blame))
assert len(questions)==2496*24 and len(answers)==2496*12
p=sp.run([sys.argv[1]],input=questions,stdout=sp.PIPE,check=True,timeout=60)
if p.stdout!=answers:
    at=next((i for i,(a,b) in enumerate(zip(p.stdout,answers)) if a!=b),min(len(answers),len(p.stdout)))
    raise RuntimeError(f'row {at//12} byte {at%12}: output size {len(p.stdout)}, expected {len(answers)}')
print(sys.argv[1],len(answers)//12,'rows',len(answers),'output bytes matched')
