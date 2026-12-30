# FeMoCo 135 | Adaptive seven-bit locking

**No chemistry pass in 60 raw replays.** The closest table was [26_63_20_repair_snap](exports/26_63_20_repair_snap.npz). It missed the 20 mHa limit by 2.541198692 mHa on its larger error. The certified #134 reference remains 259,119,820.09587416.

No qualifying table reached record verification. There is no official score or submission archive. Circuit checks below are diagnostic only.

## Base tables and repairs

All values come from the SHA-pinned raw FCIDUMP and the original angle-word evaluator. A pass requires both errors at most 20 mHa, a valid gap domain, E_gap above 3.914898 Ha and Lambda above 49. The gap domain is recorded separately in each replay.

|Table|e1 (mHa)|e2 (mHa)|E_gap (Ha)|Lambda|Effective lambda|Q|T_nl|
|---|---:|---:|---:|---:|---:|---:|---:|
|[24_63_24_base](receipts/24_63_24_base.raw.json)|19.093910860|22.731089670|3.9179128914|283.868997226|46.999978362|390|5462|
|[24_63_24_repair](receipts/24_63_24_repair.raw.json)|19.830273015|22.695690743|3.9149120000|284.347497720|47.021955787|390|5462|
|[24_63_24_repair_snap](receipts/24_63_24_repair_snap.raw.json)|19.829550139|22.695690743|3.9149120599|284.347499876|47.021956323|390|5462|
|[24_63_22_base](receipts/24_63_22_base.raw.json)|22.102278570|23.435336805|3.9185599285|284.024068689|47.016758254|390|5245|
|[24_63_22_bestbase](receipts/24_63_22_bestbase.raw.json)|20.153862299|23.435336805|3.9156758097|284.029804531|47.000050560|390|5245|
|[24_63_22_presnap](receipts/24_63_22_presnap.raw.json)|21.076231227|23.435336805|3.9156757975|284.028477602|46.999939938|390|5245|
|[24_63_22_repair](receipts/24_63_22_repair.raw.json)|19.553593135|23.400813581|3.9149120000|284.463152784|47.031583907|390|5245|
|[24_63_22_repair_snap](receipts/24_63_22_repair_snap.raw.json)|19.508232918|23.400813581|3.9149120549|284.462920589|47.031564907|390|5245|
|[D24_k2_base](receipts/D24_k2_base.raw.json)|25.852332375|31.428590575|3.9149120518|284.593666745|47.042446952|390|5462|
|[D24_k2_presnap](receipts/D24_k2_presnap.raw.json)|27.932301484|31.428590575|3.9149120000|284.578548178|47.041188446|390|5462|
|[D24_k2_repair](receipts/D24_k2_repair.raw.json)|20.241321743|31.751732692|3.9149120000|285.615273972|47.127388968|390|5462|
|[D24_k2_repair_snap](receipts/D24_k2_repair_snap.raw.json)|20.231552008|31.751732692|3.9149120500|285.622495807|47.127989187|390|5462|
|[26_63_20_base](receipts/26_63_20_base.raw.json)|19.449670070|22.574335430|3.9150360482|284.257438663|47.015196813|390|5209|
|[26_63_20_presnap](receipts/26_63_20_presnap.raw.json)|19.909939061|22.574335430|3.9150360478|284.256033578|47.015079807|390|5209|
|[26_63_20_repair](receipts/26_63_20_repair.raw.json)|19.824748753|22.541198692|3.9149120000|284.691308651|47.050571783|390|5209|
|[26_63_20_repair_snap](receipts/26_63_20_repair_snap.raw.json)|19.364927650|22.541198692|3.9149120531|284.692153676|47.050642411|390|5209|

## When two-body error crossed the limit

The lock log samples the input, stage 1 and every tenth stage. The first crossing is the first recorded sample above the threshold. Only the completed angle tables go through the independent raw evaluator.

|Seed|Selected tree|Initial e2|First stage over 20|Final lock e2|Max projector change|
|---|---|---:|---:|---:|---:|
|24_63_24|T167_refined|13.471896|160|22.731093|8.881784197001252e-16|
|24_63_22|T212_refined|14.911524|150|23.435340|8.881784197001252e-16|
|D24_k2|inherited|15.785020|80|31.419332|7.771561172376096e-16|
|26_63_20|cluster|14.429721|160|22.574337|1.0547118733938987e-15|

For 24/63/22, the original final snap increased e1 to 22.102279 mHa. The checkpoint named bestbase retains the improved fit at 20.153862 mHa. The subsequent unconstrained repair reduced e1 below the limit while leaving e2 above it. The initial errors above are measured after correction of the supplied seeds. The free trees competed with the physical spectral tree using the same local refinement and price. D24_k2 inherited its own tree. The projection used exact sign transport, including +32 endpoints, with no clipping of locked words. The frozen D24_k2 suffix covers 31,760 words over all 1,588 addresses. Its one-body refit uses fixed columns 55 through 74 in place of the unconstrained one-body solve.

## Non-colliding followers

Each L12 transition uses its preceding batch and three zero ANF masks (9, 11, 13). The pairs are disjoint. The L15 projection enumerates a shared residue independently per row and lane, with no cross-row XOR. Each pair or run is frozen during grid descent and coupled refitting. Free rotations were reordered only when they commute. When every disjoint parent failed, the mixed controls started from the lowest maximum error. The 24/63/22 control set also includes B10, B12 and B14 plus B4, B5, B7 and B8.

|Table|e1 (mHa)|e2 (mHa)|Max error (mHa)|CCX/pass, diagnostic|
|---|---:|---:|---:|---:|
|[24_63_22_l12_2](receipts/24_63_22_l12_2.raw.json)|88.543740|98.244738|98.244738|unmeasured|
|[24_63_22_l12_3](receipts/24_63_22_l12_3.raw.json)|120.506629|92.083320|120.506629|unmeasured|
|[24_63_22_l12_4](receipts/24_63_22_l12_4.raw.json)|147.082812|171.936368|171.936368|unmeasured|
|[24_63_22_l12_5](receipts/24_63_22_l12_5.raw.json)|219.812850|254.182841|254.182841|unmeasured|
|[24_63_22_mix2_m16](receipts/24_63_22_mix2_m16.raw.json)|271.884944|154.493691|271.884944|unmeasured|
|[24_63_22_mix2_m20](receipts/24_63_22_mix2_m20.raw.json)|186.686024|113.083617|186.686024|unmeasured|
|[24_63_22_mix3_m16](receipts/24_63_22_mix3_m16.raw.json)|359.287697|135.222572|359.287697|unmeasured|
|[24_63_22_mix3_m20](receipts/24_63_22_mix3_m20.raw.json)|195.290975|127.110152|195.290975|unmeasured|
|[24_63_22_pure10_m16](receipts/24_63_22_pure10_m16.raw.json)|651.359492|297.125026|651.359492|unmeasured|
|[24_63_22_pure10_m18](receipts/24_63_22_pure10_m18.raw.json)|562.850100|297.928670|562.850100|unmeasured|
|[24_63_22_pure10_m20](receipts/24_63_22_pure10_m20.raw.json)|319.615131|178.854208|319.615131|unmeasured|
|[24_63_22_pure12_m16](receipts/24_63_22_pure12_m16.raw.json)|1113.152299|361.224438|1113.152299|unmeasured|
|[24_63_22_pure12_m18](receipts/24_63_22_pure12_m18.raw.json)|912.388708|355.956630|912.388708|unmeasured|
|[24_63_22_pure12_m20](receipts/24_63_22_pure12_m20.raw.json)|607.770898|203.254719|607.770898|unmeasured|
|[24_63_22_pure6_m16](receipts/24_63_22_pure6_m16.raw.json)|265.759806|161.622535|265.759806|unmeasured|
|[24_63_22_pure6_m18](receipts/24_63_22_pure6_m18.raw.json)|229.540573|131.466980|229.540573|unmeasured|
|[24_63_22_pure6_m20](receipts/24_63_22_pure6_m20.raw.json)|143.628144|90.772332|143.628144|unmeasured|
|[24_63_22_pure8_m16](receipts/24_63_22_pure8_m16.raw.json)|483.164187|196.023421|483.164187|unmeasured|
|[24_63_22_pure8_m18](receipts/24_63_22_pure8_m18.raw.json)|424.715205|158.967946|424.715205|unmeasured|
|[24_63_22_pure8_m20](receipts/24_63_22_pure8_m20.raw.json)|216.265280|112.370197|216.265280|unmeasured|
|[24_63_24_l12_2](receipts/24_63_24_l12_2.raw.json)|82.800419|97.102107|97.102107|unmeasured|
|[24_63_24_l12_3](receipts/24_63_24_l12_3.raw.json)|107.252401|86.828826|107.252401|unmeasured|
|[24_63_24_l12_4](receipts/24_63_24_l12_4.raw.json)|129.645106|135.891886|135.891886|unmeasured|
|[24_63_24_l12_5](receipts/24_63_24_l12_5.raw.json)|216.107207|179.233516|216.107207|unmeasured|
|[24_63_24_mix2_m16](receipts/24_63_24_mix2_m16.raw.json)|341.786060|185.679093|341.786060|unmeasured|
|[24_63_24_mix2_m20](receipts/24_63_24_mix2_m20.raw.json)|237.391130|91.149212|237.391130|unmeasured|
|[24_63_24_pure10_m16](receipts/24_63_24_pure10_m16.raw.json)|603.624390|271.782103|603.624390|[3760](receipts/24_63_24_pure10_m16.cost.json)|
|[24_63_24_pure10_m18](receipts/24_63_24_pure10_m18.raw.json)|512.006245|256.742205|512.006245|[3987](receipts/24_63_24_pure10_m18.cost.json)|
|[24_63_24_pure10_m20](receipts/24_63_24_pure10_m20.raw.json)|363.199483|199.306019|363.199483|[4129](receipts/24_63_24_pure10_m20.cost.json)|
|[24_63_24_pure12_m16](receipts/24_63_24_pure12_m16.raw.json)|1194.749272|326.400708|1194.749272|[3599](receipts/24_63_24_pure12_m16.cost.json)|
|[24_63_24_pure12_m18](receipts/24_63_24_pure12_m18.raw.json)|910.617670|437.908889|910.617670|[3871](receipts/24_63_24_pure12_m18.cost.json)|
|[24_63_24_pure12_m20](receipts/24_63_24_pure12_m20.raw.json)|631.463202|273.813654|631.463202|[4039](receipts/24_63_24_pure12_m20.cost.json)|
|[24_63_24_pure6_m16](receipts/24_63_24_pure6_m16.raw.json)|301.845238|152.299334|301.845238|[4076](receipts/24_63_24_pure6_m16.cost.json)|
|[24_63_24_pure6_m18](receipts/24_63_24_pure6_m18.raw.json)|238.808466|126.615919|238.808466|[4216](receipts/24_63_24_pure6_m18.cost.json)|
|[24_63_24_pure6_m20](receipts/24_63_24_pure6_m20.raw.json)|168.377479|87.132105|168.377479|[4292](receipts/24_63_24_pure6_m20.cost.json)|
|[24_63_24_pure8_m16](receipts/24_63_24_pure8_m16.raw.json)|437.457721|182.813535|437.457721|[3917](receipts/24_63_24_pure8_m16.cost.json)|
|[24_63_24_pure8_m18](receipts/24_63_24_pure8_m18.raw.json)|346.474932|156.333854|346.474932|[4115](receipts/24_63_24_pure8_m18.cost.json)|
|[24_63_24_pure8_m20](receipts/24_63_24_pure8_m20.raw.json)|247.924653|125.364734|247.924653|[4214](receipts/24_63_24_pure8_m20.cost.json)|
|[26_63_20_l12_2](receipts/26_63_20_l12_2.raw.json)|87.922373|97.314133|97.314133|unmeasured|
|[26_63_20_l12_3](receipts/26_63_20_l12_3.raw.json)|119.882248|143.987101|143.987101|unmeasured|
|[26_63_20_l12_4](receipts/26_63_20_l12_4.raw.json)|152.628556|201.733647|201.733647|unmeasured|
|[26_63_20_l12_5](receipts/26_63_20_l12_5.raw.json)|203.615218|206.281489|206.281489|unmeasured|
|[26_63_20_mix2_m16](receipts/26_63_20_mix2_m16.raw.json)|358.506308|153.447366|358.506308|unmeasured|
|[26_63_20_mix2_m20](receipts/26_63_20_mix2_m20.raw.json)|214.737163|119.737127|214.737163|unmeasured|

**Diagnostic compilation.** 12 pure L15 tables have exact counts for the emitted schedules. Each uses 15 loaders. The #131 dense 3|8 schedule uses the zero sign parity, and #136 supplies the 4|7 schedule for reduced ranks. Each binary was decoded, reserialized and symbolically checked on all legal addresses, with at most 128 loader qubits, zero Z_POW and no conditional CCZ. These are counts for this search budget. Other compilation plans could be cheaper.

The nondominated controls by CCX and larger chemistry error are 24_63_24_pure12_m16, 24_63_24_pure10_m16, 24_63_24_pure8_m16, 24_63_24_pure6_m16, 24_63_24_pure8_m20, 24_63_24_pure6_m18, 24_63_24_pure6_m20. None qualifies for an official score. The arithmetic-only values in results.json use effective lambda multiplied by Q and by (T_nl + 2 times CCX/pass).

## Evidence and limits

- The solver recorded 25 abnormal line-search stops among 56 coupled fits. The [solver log](results.json) includes the termination and iteration count of every fit. Endpoints are measured results. They do not prove the best attainable chemistry. The distant controls used shorter refits, as described in [reproduction notes](REPRODUCE.md).
- Peak working set for one numerical worker was 910,004,224 bytes. CUDA peaked at 1141.63 MiB allocated and 1422.00 MiB reserved under the 2,800 MiB cap. These counters omit driver memory. Device snapshots are in receipts.
- [Input provenance](receipts/inputs135.json), [word and rank audit](receipts/audit135.json), [full events](runs/events.jsonl), [raw metrics and trajectories](results.json), [chart](trajectory.html), [checksums](SHA256SUMS.txt). No uploads or external file edits.

## Sensitivity of the proposed 24/63/22 mix

At effective lambda 46.94, Q of 390 and T_nl of 5,245, the largest integer count below 244M is 4,041 CCX per pass. Assume eight 301-CCX leaders and three 200-CCX L12 loaders. Four rank-20 L15 loaders priced at the 261 CCX seen in the 24/63/24 controls give 4,052 CCX and 244,374,803.40. Substituting 258 CCX from the [separate #136 fixture](inputs/reference136.json) gives 4,040 CCX and 243,935,445.00. The latter requires effective lambda below 46.95242219. Neither calculation is a measured score for the mix.

## Native circuit control

The lowest-count pure control, 24_63_24_pure12_m16, used **3,599 CCX/pass**. The [native Kickmix replay](receipts/native135.json) recovered all 75 words at 1,588 addresses, with 64 shots per address per direction across four salts. It used 128 loader qubits, zero Z_POW and zero conditional CCZ. Word, phase, selection and scratch errors were all zero. The separate symbolic tests rejected 150 injected faults.

Its raw errors were 1194.749272 and 326.400708 mHa. The arithmetic product is 248,450,511.43. Both errors exceed 20 mHa, so this control is ineligible.
