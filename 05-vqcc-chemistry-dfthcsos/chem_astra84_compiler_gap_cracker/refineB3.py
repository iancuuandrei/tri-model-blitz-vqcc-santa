from exchange84 import *
for seed,cut in [(177,13),(278,14),(885,13),(621,13)]:
    if exchange('f10',3,seed,cut,2,21).get('hi',999)<=173:break
for seed,cut in [(177,14),(278,13)]:
    if exchange('f10',0,seed,cut,8,21).get('hi',999)<=183:break
print(rss())
