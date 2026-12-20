"""Lexical view for conservative screening only. Proof tools see the original RTL."""
import re

COMMENT=re.compile(rb'//[^\r\n]*|/\*.*?\*/',re.S)
HINT=re.compile(rb'(?i)(?:\x60|translate|synopsys|synthesis|synthesi[sz]e|verilator|pragma|syn_|full_case|parallel_case|'
                rb'dont_touch|preserve|blackbox|clock_gating|set_(?:false|multicycle|input|output)|'
                rb'\b(?:assum\w*|assert\w*|restrict\w*|keep|sdc|protect|constraint\w*)\b)')
# Only one pre-module timescale with legal unit and precision is admitted.
SCALE=re.compile(rb'\A[ \r\n\t]*(\x60timescale[ \t]+(1|10|100)[ \t]*(s|ms|us|ns|ps|fs)[ \t]*/'
                 rb'[ \t]*(1|10|100)[ \t]*(s|ms|us|ns|ps|fs))[ \t]*\r?\n')

def lexical(src):
    if len(src)>1000000 or not src.isascii() or b'\0' in src:raise ValueError('source encoding or size')
    def clean(m):
        body=m[0]
        if HINT.search(body) or (body.startswith(b'/*') and b'/*' in body[2:]):
            raise ValueError('comment directive or nested comment')
        return re.sub(rb'[^\r\n]',b' ',body)
    masked=COMMENT.sub(clean,src)
    if b'/*' in masked or b'*/' in masked:raise ValueError('unterminated or ambiguous comment')
    if b'"' in masked:raise ValueError('string literal')
    found=SCALE.match(masked)
    scale=b''
    if found:
        def rank(n,unit):return len(n)-1-3*(b's',b'ms',b'us',b'ns',b'ps',b'fs').index(unit)
        if rank(found[2],found[3])<rank(found[4],found[5]):raise ValueError('timescale precision')
        scale=src[found.start(1):found.end(1)]
        if scale!=found[1]:raise ValueError('interleaved timescale comment')
        masked=masked[:found.start(1)]+b' '*len(scale)+masked[found.end(1):]
    if b'\x60' in masked:raise ValueError('unverified directive')
    return masked,scale

def inherit(src,data,canonical):
    if canonical or data is None or src==data:return data
    visible,scale=lexical(src)
    start=re.match(rb'\s*(?=module\b)',visible)
    if start is None:raise ValueError('expected module')
    header=src[:start.end()]
    # Keep the source preamble, including notices and the exact timescale.
    if not header.strip():return data
    if lexical(data)[1]:raise ValueError('unexpected proposal directive')
    return header+b'\n'+data

