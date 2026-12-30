from bounds84 import *
def verify():
    lib=ct.CDLL(str(ROOT/'incidence84.dll'));lib.scan.argtypes=[ct.c_void_p]*2;lib.scan.restype=ct.c_int
    y=table('77')[0];receipt=read('bounds.json');rows=[]
    for k in (12,14):
        A,ix,fan=coeffs(*ends(y,k))
        for i,cols in enumerate(G555):
            meta=receipt['three_fives'][str(k)][i]
            assert meta['inside']==0 and meta['max_planes_in_one_extension']==1
            X=A[:,cols].reshape(92,115)
            N=lead._gf2_nullspace(X).reshape(24,5,23)
            P=np.zeros((32,23),'u4')
            for j in range(1,32):
                P[j]=[pack(v) for v in np.bitwise_xor.reduce(N[:,list(bits(j))],axis=1).T]
            R=np.zeros(5,'u8');q=lib.scan(P.ctypes.data,R.ctypes.data)
            # For extension dimension at most three there are no more than
            # seven quotient points, and no more than seven quotient lines.
            full_pairs=7*(q+1)
            assert R[0]==6*155*156//2-155 and 47+full_pairs<91
            rows.append(dict(k=k,columns=cols,systems=R[0],max_joint_nullity=R[1],solutions=R[2],
                repeated_lines=R[3],max_pairs_per_line=q,max_pairs_per_point=1,full_pairs_upper=full_pairs,
                span_upper_at_47=47+full_pairs,fixed_block_writes_lower=48))
            print(rows[-1],flush=True)
    save('incidence.json',dict(blocks=rows,per_loader_lower_in_fixed_three_groups=144,peak=rss()))
if __name__=='__main__':verify()
