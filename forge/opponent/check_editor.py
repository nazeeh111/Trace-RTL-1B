"""Ordinary Verilog syntax, concrete truth tables and unsafe response rejection."""
from editor import parse as action
from verbs import Graph,parse,compile_expr

def run():
    for source,expected in [('a|b&~c',lambda a,b,c:a|b&~c),
        ('~a ? b : !c ? a : b',lambda a,b,c:(b if not a else a if not c else b)),
        ("(a ^ b) & (1'b1 | c)",lambda a,b,c:a^b),
        ("~((a ^ (b|c))&c)",lambda a,b,c:~((a^(b|c))&c))]:
        g=Graph(3)
        tool=action('assign y = '+source+';')
        assert tool.startswith('edit ')
        tree=parse(tool.split()[1])
        for i in range(8):
            combo=[i>>k&1 for k in range(3)]
            assert compile_expr(tree,g,combo)==(expected(*combo)&1)
    assert action('merge syn2 balance dc2')=='merge syn2 balance dc2'
    for text in ('assign y = a; assign z = a;', 'assign y = $test(a);','share dc2; skip',
                 'share', '(){a}', 'assign y = z;', 'repeat 9', 'assign y = ((b);'):
        try:action(text)
        except ValueError:continue
        raise AssertionError(text)
    print('four expressions on all inputs, a tool call and eight rejected responses')

if __name__=='__main__':run()

