from pathlib import Path
p=Path('banks84.py');s=p.read_text('utf8')
a='        blocks=chunks(ps,free+frozen,cap,rng)'
b="""        if z.get('late') is not None:
            # At four low products the high register has one extra slot. Emit
            # every pair independent of the deferred monomial before building it.
            late=z['late'];early=[p for p in ps if not ((p[1]|p[2])>>late)&1]
            rest=[p for p in ps if ((p[1]|p[2])>>late)&1]
            assert len(q)==92 and cap==90 and cols==[5,6,9,10,15]
            assert len(_span(free+frozen+[v for p in rest for v in p[3:]]))<=cap
            order=[i for i in range(5) if i!=late]+[late]
            order=sorted(order[:-1],key=lambda i:cols[i].bit_count())+[late]
            c1=[cols[i] for i in order[:-1]]
            release([v for p in early for v in p[3:]])
            build=begin(c1);B=_lookup(q,MA)
            for s0,yy,zz,ff,gg in early:
                remap=lambda m:sum(((m>>i)&1)<<j for j,i in enumerate(order[:-1]))
                event_product((s0,remap(yy),remap(zz),ff,gg),B,c1)
            want=[v for p in rest for v in p[3:]]
            keep=_intersect_spans([v&MA for v in q.values()],free+frozen+want,92)
            release(keep)
            L={1<<i:i for i in range(4)}
            L.update(dict(zip(c1,[w for a,b,w in build])))
            mon=cols[late];a,b=factors(mon,L);w=alloc();reserved.add(w);L[mon]=w
            last=(L[a],L[b],w);build=build+[last]
            Lmask|=1<<mon
            events.append(('start',cols,[last],[L[c] for c in cols]))
            steer(want,cap)
            B=_lookup(q,MA)
            for p in rest:event_product(p,B,cols)
            finish(build)
            costs.append(dict(cols=cols,capacity=[91,90],blocks=[len(early),len(rest)],writes=len(ps),high=len(hist)-begin_hi,low=5,d=z['codim'],delayed=mon))
            continue
        blocks=chunks(ps,free+frozen,cap,rng)"""
assert a in s;s=s.replace(a,b)
p.write_text(s,'utf8')
