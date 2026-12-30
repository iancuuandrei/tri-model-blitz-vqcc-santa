# SPDX-License-Identifier: Apache-2.0
from common150 import *
from verify143 import verify_single_kmb
from bench_price_table_140 import make_zc_dense_pair
from car5_quad_143 import make_car5_quad_rows
def item(k):
 tag,i=k.split('_')
 i=int(i)
 if tag=='ref':
  x,y=make_zc_dense_pair(i,1400);cq=(make_car5_quad_rows(i)<<6).astype('u1')
  x=x^cq;y=y^cq
  info=json.loads((a/'price_table_v143.json').read_text())['entries'][str(i)]['B1_dense_car5']
  raw=(a/info['kmb']).read_bytes()
  assert g.sha256_bytes(raw)==info['sha256']
  save(k,x,y,raw,dict(engine='143_reference',expected_one_way=info['exp'],components=info['comp']),'trajectory')
 else:
  z=np.load(b/'release/submission.npz')['angle_words']
  x=z[:,5*i-5:5*i].copy() if i else np.zeros((len(z),5),'u1')
  y=z[:,5*i:5*i+5].copy()
  raw=(b/f'release/angle_k_{i}.kmb').read_bytes()
  v=[278,270,270,270,225,225,270,225,225,270,176,270,176,270,176][i]
  save(k,x,y,raw,dict(engine='148_reference',expected_one_way=v),'trajectory' if i else 'strict')
run(sys.argv[1:],item)
