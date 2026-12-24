"""Build an input and expected bytes from pinned C++ steps. Run a checked follow_run if supplied."""
import json,struct,subprocess as sp,sys
from pathlib import Path as P
if not __debug__: raise RuntimeError()
d=P(__file__).resolve().parent
def word(n):return struct.pack('<I',n&0xffffffff)
def row(start,draft,t,bits=0,prior=0,inject=0):
    return b''.join(map(word,[start,draft,t,bits,bits>>32,prior,inject]))
def text(t):
    b=t.encode()
    return word(len(b))+b
def schema(t):
    if isinstance(t,bool):return word(1)+word(t)
    if isinstance(t,int):return word(2)+text(str(t))
    if isinstance(t,str):return word(3)+text(t)
    return word(5)+word(len(t))+b''.join(text(k)+schema(v) for k,v in t.items())
def generate(cut):
    keys={31:'[',32:'1',63:'2',64:'true',65:'x',95:'false',96:']',100:'</think>',12:'}',127:'{'}
    if cut:
        del keys[64],keys[95]
    data=word(128)+b''.join(text(keys.get(i,'')) for i in range(128))+word(1)
    gold=b''
    count=0
    for line in (d/'rows.log').read_text().splitlines():
        if not line.startswith('CASE '):continue
        _,kind,budget,tail=line.split(' ',3)
        kind,budget=int(kind),int(budget)
        if (kind in (3,5))!=cut:continue
        count+=1
        vals=[]
        for i in range(3):
            x,tail=tail.split('] ',1)
            vals.append(json.loads(x+']'))
        drafts,given,taken=vals
        n,why,*scores=tail.split()
        assert len(scores)==len(given)
        n=int(n)
        obj={1:{'type':'number'},4:{'type':'object','properties':{},'additionalProperties':False}}.get(kind,
            {'type':'array','items':{'type':'boolean'},'minItems':1,'maxItems':1})
        assert n<=len(taken)<=budget and given[:len(taken)]==taken
        data+=schema(obj)+word(100 if kind in (2,5) else -1)+word(budget)+word(len(given))
        for i,g in enumerate(given):data+=row(i==0,drafts[i] if i<len(drafts) else -1,g,int(scores[i]))
        for i,t in enumerate(taken):
            code={'End':1,'Limit':2}.get(why,0) if i==len(taken)-1 else 0
            gold+=word(0)+word(0)+word(code)+word(t)+word(i<n)
        if why=='Stuck': gold+=word(3)+word(0)+word(5)
        if why=='Numbers':
            assert int(scores[len(taken)])==0x7ff0000000000000
            gold+=word(1)+word(1)+word(4)
        gold+=word(9)
    if not cut:
        for mismatch in (0,1):
            for world in (1,2,4):
                assert f'CARRY {world} {mismatch} [ 31 ] [ 64, 96 ]' in (d/'rows.log').read_text().splitlines()
            data+=schema({'type':'array','items':{'type':'boolean'},'minItems':1,'maxItems':1})+word(-1)+word(3)+word(4)
            # The ignored row must neither consume the grammar state nor count towards the budget.
            for first,draft,token in [(1,95 if mismatch else -1,31),(0,-1,-1),(1,64,64),(0,-1,96)]:
                data+=row(first,draft,token,0x7ff0000000000000 if token==-1 else 0)
            gold+=b''.join(map(word,[0,0,0,31,0,0,0,0,64,1,0,0,1,96,0,9]))
            count+=1
        logs=(d/'rows.log').read_text().splitlines()
        for trigger in (0,1):
            outputs=[list(map(int,line.split()[1:])) for line in logs if line.startswith('SECOND ') and int(line.split()[2])==trigger]
            assert [o[0] for o in outputs]==[1,2,4] and all(o[2:]==outputs[0][2:] for o in outputs)
            first,last,reason,*mask=outputs[0][2:]
            assert (first,last,reason)==((65,64,0) if trigger else (31,64,2))
            assert mask==([0xfffffffd]+[0xffffffff]*3 if trigger else [0,0,0x80000001,0])
            data+=schema({'type':'array','items':{'type':'boolean'},'minItems':1,'maxItems':1})
            data+=word(100 if trigger else -1)+word(3 if trigger else 2)+word(3)
            for start,draft,t in [(1,100 if trigger else -1,first),(0,-1,-1),(2,-1,last)]:
                data+=row(start,draft,t,0x7ff0000000000000 if t==-1 else 0)
            gold+=b''.join(map(word,[0,0,0,first,0,1,*mask,0,0,reason,last,0,9]))
            count+=1
        assert 'Direct hook rejected EOS before the trigger' in (d/'rows.log').read_text()
        data+=schema({'type':'array','items':{'type':'boolean'},'minItems':1,'maxItems':1})+word(100)+word(1)+word(1)
        data+=row(1,-1,1)
        gold+=word(3)+word(0)+word(5)+word(9)
        count+=1
    return count,data,gold
n=0
for cut in (False,True):
    count,data,gold=generate(cut)
    n+=count
    print(count,'records',len(data),'input bytes',len(gold),'expected bytes')
    if len(sys.argv)>1:
        got=sp.check_output([sys.argv[1]],input=data,timeout=120)
        if got!=gold:
            at=next((i for i,(a,b) in enumerate(zip(got,gold)) if a!=b),min(len(got),len(gold)))
            raise SystemExit(f'byte {at} mismatch. Expected {gold[at:at+12].hex()}, got {got[at:at+12].hex()}')
assert n==240,n
print('Supplied executable matched.' if len(sys.argv)>1 else 'Fixtures validated only. No checked Rattle executable supplied.')
