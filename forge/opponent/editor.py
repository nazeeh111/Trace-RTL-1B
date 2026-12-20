"""A local, unconstrained text agent. Only validated actions reach tools.

Each turn can replace a repeated Boolean expression in the circuit, or
call a whole-circuit synthesis tool with an ABC pass list. At decoding
time there is no token grammar. We parse literal Verilog expressions into
a safe single-bit IR and never execute generated code.
"""
import re
from verbs import PASSES,LETTERS,Compiler,motif,describe

def prompt(module,history):
    g=Compiler(module,1).run()
    form,hits=motif(g)
    choices={'share':'share arithmetic','prefix':'parallel carries','planes':'group mux banks','merge':'combine alternative circuits'}
    for trial in history:
        verb=trial.get('program','').split(' ',1)[0]
        choices.pop(verb,None)
    available=', '.join(f'{name} ({description})' for name,description in choices.items())
    instructions=f"""Reduce mapped circuit area and satisfy 2 ns. Respond with ONE action, no explanation.
Write Verilog to replace every use of the indicated pattern: assign y = expression;
Use its one-bit variables, ~ & ^ | ?: and parentheses. Preserve its entire truth table.
Or call one of these remaining whole-design tools: {available}.
A tool name must be followed by 1 to 5 synthesis passes chosen from dc2 syn2 balance factor rewrite rewriteall resub fraig dch skip.
Return the tool call or Verilog line only."""
    message=describe(module)+f'. Initial AND graph {g.score()[0]} gates, depth {g.score()[1]}.'
    if form:message+=f'\nRepeated Verilog ({len(hits)} uses): assign y = {form};'
    else:message+='\nNo repeated pattern. Use one whole-design tool.'
    if history:message+='\nObserved actions and results. Try a different solution or repair a failed one.'
    for r in history:
        answer=r.get('area')
        status=f"area {answer:.2f} slack {r['slack']:.3f}" if answer is not None else r.get('error','rejected')
        prior=r.get('program','')
        if not prior.startswith('edit '):
            prior=' '.join(prior.split()[1:])+' (tool already used)'
        message+='\n'+prior[:135]+' -> '+status
    return f'<|im_start|>system\n{instructions}<|im_end|>\n<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'

TOKENS=re.compile(r"1'[bBdDhH][01]|[01a-e]|[~!&|^?:()]")
PRECEDENCE={'|':1,'^':2,'&':3}

def translate(text):
    # The target runtime requires fully parenthesized binary operations.
    # Reconstruct that syntax with Verilog precedence and associativity.
    if len(text)>240:raise ValueError('expression length')
    bits=re.sub(r'\s+','',text)
    tokens=TOKENS.findall(bits)
    if not tokens or ''.join(tokens)!=bits or len(tokens)>100:raise ValueError('unsupported token')
    pos=0
    def take(k=None):
        nonlocal pos
        if pos==len(tokens) or (k is not None and tokens[pos]!=k):raise ValueError('expression syntax')
        op=tokens[pos];pos+=1
        return op
    def atom():
        token=take()
        if token in ('~','!'):return '~'+atom()
        if token in LETTERS:return token
        if token=='(':
            value=expression()
            take(')')
            return value
        if token[-1] in '01':return ('(a&~a)','(a|~a)')[int(token[-1])]
        raise ValueError('operand')
    def expression(priority=0):
        left=atom()
        while pos<len(tokens):
            op=tokens[pos]
            if op=='?' and priority==0:
                take('?')
                high=expression();take(':')
                left='('+left+'?'+high+':'+expression()+')'
                continue
            if op not in PRECEDENCE or PRECEDENCE[op]<priority:break
            take()
            left='('+left+op+expression(PRECEDENCE[op]+1)+')'
        return left
    tree=expression()
    if pos!=len(tokens) or len(tree)>112:raise ValueError('trailing text or expression size')
    return tree

def parse(text):
    content=text.replace('```verilog','').replace('```','').strip()
    match=re.fullmatch(r'assign\s+y\s*=\s*([^;]+)\s*;',content)
    if match:return 'edit '+translate(match[1])+' dc2 balance'
    parts=content.split()
    if (2<=len(parts)<=6 and parts[0] in ('merge','share','prefix','planes')
        and all(k in PASSES for k in parts[1:])):return ' '.join(parts)
    raise ValueError('invalid tool call')

