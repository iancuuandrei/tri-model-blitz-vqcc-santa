from pathlib import Path
p=Path('experiment.py')
s=p.read_text()
s=s.replace("'huffman','mild'","'huffman','mild','native','refined'")
s=s.replace("    rows=[]\n    with Checks(log) as checks:",'''    prev=log.path.parent/'continuous'
    onset=states.read(prev/json.loads((prev/'report.json').read_text())['state'])['edges']
    extra={'native':onset}
    if 'refined' in configs:
        from trees import improved
        refined,meta=improved(u,w,[onset,skew,cluster])
        extra['refined']=refined
        log('refined_tree',**stats(u,w,refined),**meta)
    rows=[]
    with Checks(log) as checks:''')
s=s.replace("{'skew':skew,'both':skew,'huffman':huff}","{'skew':skew,'both':skew,'huffman':huff,**extra}")
s=s.replace("('flat','both','strong','mild')","('flat','both','strong','mild','native','refined')")
s=s.replace("{'strong':6.e-5,'mild':1.2e-5}","{'strong':6.e-5,'mild':1.2e-5,'refined':4.5e-5}")
p.write_text(s)
