# SPDX-License-Identifier: Apache-2.0
"""Combine corrected final division, selected schedule, optimized S3 and
the four-coordinate source through the dense phase without state reload."""
from last import *
def main():
    d,new=ready();q='--fast' in sys.argv
    r=integrated(q,True,877,kernel=new,folded=Mixed,make_input=mixed,gain=gains(),
                 word_oracle=lambda t:word(d,t))
    assert r['total_T']==212050 and r['lifetimes']['scan']['pending']==3048
    if not q:
        prev=load(R28/'receipts'/'linked4.json')['VERIFIED']['physical']
        for k in ('raw_sha','reference_tape_sha','source_sha','padded_sha','scan_sha','opening'):
            assert r[k]==prev[k],k
        for k in ('phase_sha','support_sha','mask_sha','selector_lane_pairs','payload_basis_lane_pairs'):
            assert r['scan'][k]==prev['scan'][k],k
    save('safe4',dict(physical=r,order=list(d.D)),"Four real low jets and 31 supplied digits. Does not include tape extraction, irregular controls or other zero pivots.")
if __name__=='__main__':main()
