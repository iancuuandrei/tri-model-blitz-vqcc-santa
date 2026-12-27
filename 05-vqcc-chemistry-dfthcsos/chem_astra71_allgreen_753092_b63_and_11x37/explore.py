from synth import *
def material(name):
    t=load(Path("inputs")/name)
    ix=list(range(75));ix[2],ix[3]=3,2
    q=t["angle_words"];e=t["tree_edges"]
    q,tags=gauge(q[:,ix],e[ix])
    return q,tags
def look():
    q,tags=material("submission_v3.npz")
    options={}
    path=Path("logs/seeds.json")
    if path.exists():options=json.loads(path.read_text())
    for k in range(15):
        if str(k) in options:continue
        g=grid(q,k,7);start=time.time()
        for u in range(320):
            seed=710000+401*k+u
            p=choose_planes(g,seed,2)
            if len(p)==96:break
        print(k,seed,len(p),round(time.time()-start,2),flush=True)
        options[str(k)]=seed;path.write_text(json.dumps(options,indent=2))
if __name__=='__main__':look()
