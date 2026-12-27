from r2_bound import read,Path,json
def generate():
    brief={}
    cases=read('amp');cases.update(read('repair'))
    for key,c in read('bound').items():
        if key[0]!='d':continue
        row=cases[key];m=key[1];L=key[3];head=read('head')['m'+m+'L'+L]['products']
        assert row['results']['fit']['bad']==0
        base=c['front']+c['suffix']+c['rps']+row['cost']+c['conditional_encoder']
        assert abs(base+c['left_before_ho_head_routing']['52000']-52000/34)<1e-6
        brief[key]=dict(front=c['front'],suffix=c['suffix'],rps=c['rps'],charge=row['cost'],
            head=head,isolated_converter=c['conditional_encoder'],subtotal=base,
            remaining_with_head={g:g/34-base-head for g in [48000,52000,55000]},
            alternate_lowbank=base+head+(151 if L=='3' else 0),
            full_literal_score=c['complete_score']+34*(head-c['head']['products']))
    print(json.dumps(brief,indent=2))
    Path('r2_vote.json').write_text(json.dumps(brief,indent=2)+'\n')
if __name__=='__main__':generate()