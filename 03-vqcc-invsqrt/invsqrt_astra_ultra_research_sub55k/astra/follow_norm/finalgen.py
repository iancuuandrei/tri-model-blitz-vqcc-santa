from env_local import *
from compressgen import source,gen
def make():
    d=json.load(open('compressed_spec.json'))
    plan=json.load(open('helper_plan.json'))
    for lane,mask in enumerate(plan['masks']):
        for i in range(17):
            if (mask>>i)&1:d['ops'][lane][i][3].append('hm')
    d['phases'].update(plan['terms'])
    s=source(d)
    s=s.replace("('a6','a7','a8','b2','b6','b7','b8')","('a6','a7','a8','b2','hm','b7','b8')")
    s=s.replace('            if lane == 0 and i == 4:', '''            # Postpone disjoint switches until two records have been released.
            if (lane == 0 and i == 4) or (lane == 1 and i in (5,6,7)):''')
    s=s.replace("    debt = []\n","").replace("            return aux[k] if k[0] in 'ab' else q[k]","            return q[k] if k.isdecimal() else aux[k]")
    s=s.replace("        todo = []\n","").replace("""            if term.startswith('3*'):
                todo.append(loc(term[2:]))
            elif '*' in term:""","""            if '*' in term:""").replace('        if todo:\n            debt.append((m,todo))\n','')
    s=s.replace("""    erase('a8')
    erase('b8')""","""    erase('a8')
    aux['b6'] = c.alloc()[0]
    for i, terms in ((7,'2468'), (6,'48'), (5,'26')):
        a, b, _, records = routes[1][i]
        control = q[terms[0]]
        for j in terms[1:]:
            c.cx(q[j], control)
        switch(1, a, b, control, records)
        for j in terms[1:]:
            c.cx(q[j], control)
    erase('b8')""")
    s=s.replace("('p8','a7','b7','p7','a6','b6')","('p8','a7','b7','hm','p7','a6','b6')")
    a=s.index('    # The mutually exclusive surviving outcomes')
    b=s.index('    tag = c.hmr(z)',a)
    s=s[:a]+'''    # Now z = (m6 OR original_m4) AND P3. The retained classical
    # bits m6 and m4 are disjoint, so only one CZ repair can fire.
    prior = [m6,m4]
'''+s[b:]
    return s
if __name__=='__main__':gen(sys.argv[1] if len(sys.argv)>1 else 'mix',make())

