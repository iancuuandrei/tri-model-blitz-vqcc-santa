# SPDX-License-Identifier: Apache-2.0
from common import *
import compile_table as d
from algebra import pack,each,dot
from priority66_153 import _mapped_pairs,solve_block_plane143,emit_staged_47_153
from gl_general_153 import synthesize_word_basis_transform,unpack_bits_35,pack_bits_35
def data(w,dead,k):
    return build_full_bank_toggles(*pair(w,k),*pair(dead,k),k not in (5,8),k not in (4,7),4,k>8)
def collapse(w,dead,k):
    fd=data(w,dead,k)
    groups=G555 if k<9 else [P66,Q66]
    edits,st=collapse_blocks_with_deadcells(fd,groups,target_d_phi=[22]*len(groups),try_multi_block_per_bank=True)
    print(k,st,sum(map(len,fd['bank_gens'])),flush=True)
    return apply_edits_to_words(w,k,edits)
if __name__=='__main__':
    w,fac,_=load_candidate_input(Z)
    dead=compute_givens_deadmask(w,fac['tree_edges'])
    for k in [4,5,7,8,10,12,14]:
        w=collapse(w,dead,k)
        np.save(f'trial{k}.npy',w)
