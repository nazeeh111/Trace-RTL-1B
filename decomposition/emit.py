"""Emit a combinational candidate only; no implicit acceptance."""
import argparse
from evaluate import Truth,direct,load,synth

def emit(n,table,method='dag',seed=11):
    if not 2<=n<=8:raise ValueError('2 to 8 inputs supported')
    t=Truth(n)
    if type(table)!=int or not 0<=table<=t.M:raise ValueError('invalid truth table')
    if method=='dag':return direct(t,table,load(seed,'dag-'))
    if method=='tree':return synth(t,[table],'net',load(seed,'fresh-'))
    return synth(t,[table],method)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('inputs',type=int)
    p.add_argument('table',type=lambda v:int(v,0))
    p.add_argument('--method',choices=['dag','tree','support','influence','struct'],default='dag')
    p.add_argument('--seed',type=int,choices=[11,23,37],default=11)
    a=p.parse_args()
    print(emit(a.inputs,a.table,a.method,a.seed)[1],end='')
