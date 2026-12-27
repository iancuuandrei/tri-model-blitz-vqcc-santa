exec("".join(Path(p).read_text() for p in []) if False else open("01_inputs.py").read()+open("02_kernels.py").read()+open("03_engine.py").read())
t.backends.cuda.matmul.allow_tf32=False
t.cuda.init()
t.cuda.set_per_process_memory_fraction(3072*MIB/t.cuda.get_device_properties(0).total_memory)
t.empty(1,device="cuda")
native=Native()
log=Log(HERE/"diagnostics"/sys.argv[1])
r,c=SHAPES["R0"]
tie,labels,inc,p=layout(r)
raw=Raw()
raw.dual()
log("raw",stage=True,gap=raw.gap)
u,w,root=polar(raw,r,c,tie,inc,log)
e=pooled_tree(u,w,tie,root,log)
eng=Engine(raw,tie,e,c,native,log)
log("start",stage=True)
for k in range(3):
    u,w,it=eng.solve(u,w,[100,500,4400][k],"calibration",check=not k)
    log("speed",step=eng.accepted,calls=eng.calls,it=it,precise=eng.full(eng.x),stage=True)
th=angles(u,e)
frozen=np.zeros_like(th,dtype=bool)
frozen[:,0]=True
th[:,0]=np.rint(th[:,0]/STEP)*STEP
th,w,it=eng.solve(th,w,75,"chart",locked=frozen,check=True)
log("end",step=eng.accepted,calls=eng.calls,peak=mem(),stage=True)
del eng
gc.collect()
t.cuda.empty_cache()

