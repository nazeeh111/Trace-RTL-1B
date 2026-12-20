"""Recognize a small combinational Verilog process before elaboration.

Only ANSI input wires and output registers are in scope. No internal
storage, output reads, explicit sensitivities or nonblocking assignments.
Yosys also has to eliminate the process without latches or undefined bits.
"""
import re

HEADER=re.compile(rb'\s*module\s+([A-Za-z_]\w*)\s*\(([^();]*)\)\s*;\s*'
                  rb'always\s*@\s*(?:\*|\(\s*\*\s*\))\s*(.+?)\s*endmodule\s*',re.S)
PORT=re.compile(rb'\s*(?:(input(?:\s+wire)?|output\s+reg)\s+'
                rb'(?:\[\s*([0-9]+)\s*:\s*0\s*\]\s*)?)?([A-Za-z_]\w*)\s*')
TOKEN=re.compile(rb"\s+|[0-9]+'(?:[bB][01_]+|[dD][0-9_]+|[oO][0-7_]+|[hH][a-fA-F0-9_]+)"
                 rb"|[0-9][0-9_]*|[A-Za-z_]\w*|==|!=|>=|<<|>>|&&|\|\||[+\-*<>=:&~!^|?,{}();\[\]]")
WORDS={b'begin',b'end',b'case',b'endcase',b'default',b'if',b'else'}

def translation(source):
    if not re.search(rb'\balways\b',source):return None
    from dialect import lexical
    source=lexical(source)[0]
    if not re.search(rb'\balways\b',source):return None
    if (not source.isascii() or len(source)>48000 or
        re.search(rb'(?i)[\x00\\$#\x60"]|/\*|<=|===|!==|//[^\n]*(?:translate|synopsys|synthesis|pragma|full_case|parallel_case)',source)):
        raise ValueError('unsafe process construct')
    text=re.sub(rb'//[^\r\n]*',b' ',source)
    match=HEADER.fullmatch(text)
    if not match:raise ValueError('one combinational wildcard process required')
    ports={};sizes={};widths={b'input':0,b'output':0}
    kind=None
    for part in match[2].split(b','):
        p=PORT.fullmatch(part)
        if not p or (not p[1] and not kind) or p[3] in ports:raise ValueError('process ports')
        if p[1]:
            kind=p[1].split()[0]
            width=int(p[2] or b'0')+1
        sizes[p[3]]=width
        widths[kind]+=width
        ports[p[3]]=kind
    if not 1<=widths[b'input']<=512 or not 1<=widths[b'output']<=128:raise ValueError('process port bound')
    pos=0;tokens=[];body=match[3]
    while pos<len(body):
        token=TOKEN.match(body,pos)
        if not token:raise ValueError('process syntax')
        pos=token.end()
        if not token[0].isspace():tokens.append(token[0])
    if not tokens:raise ValueError('empty process')
    written=set()
    for i,tok in enumerate(tokens):
        if tok==b'=' and (i==0 or ports.get(tokens[i-1])!=b'output'):
            raise ValueError('requires assignment to a complete output')
        if not re.match(rb'[A-Za-z_]',tok) or tok in WORDS:continue
        if tok not in ports:raise ValueError('unknown name or unsupported statement')
        if ports[tok]==b'output':
            if tokens[i+1:i+2]!=[b'=']:raise ValueError('read of output register')
            written.add(tok)
    if written!={p for p,v in ports.items() if v==b'output'}:raise ValueError('unassigned output')
    if widths[b'input']<=16:return b''
    from structured import lower
    return lower(match,ports,sizes,tokens)

def recognize(source):
    return translation(source) is not None
