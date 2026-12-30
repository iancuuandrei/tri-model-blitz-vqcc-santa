<!-- SPDX-License-Identifier: Apache-2.0 -->
# FeMoCo 139 | Seven-bit B95 and B111 search

**Best measured family** — three_fit2 at 4136 CCX/pass, Q = 405, T = 14023. The projected walk score is **266,563,726.14** (+7,443,906.04 relative to #134).

**9 of 42 raw checks passed**, including 3 imported controls. No independently measured improvement over #134 has qualified for best.zip.

The pinned FCIDUMP SHA-256 is `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`. Each exported table was checked with the original evaluate_dfthc_angle_words. Both errors must be at most 20 mHa, E_gap above 3.914898 Ha, Lambda above 49 and the gap in domain. File hashes, gap and normalization values, ranks and per-loader evidence are in [results.json](results.json). No WSL certification or upload was performed.

## Verified loader families

|Table|CCX/pass|Max width|Shots/address/direction|Symbolic faults|Native faults|Q|Fixed T|Projected score|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|[three_fit2_v2](receipts/three_fit2_v2.compiled.json)|4136|128|64|165|30|405|5751|266,563,726.14|
|[pair111_fit1](receipts/pair111_fit1.compiled.json)|4140|128|64|165|30|405|5751|266,731,805.73|
|[three_fit2](receipts/three_fit2.compiled.json)|4156|128|64|165|—|405|5751|267,324,087.62|
|[flex_margin_b10_r22](receipts/flex_margin_b10_r22.compiled.json)|4157|128|64|165|30|405|5751|267,523,810.81|

All listed families passed symbolic checks and native Kickmix in both directions. Separate native mutation tests used one shot per address and injected a selection fault and a phase fault at the final address of each loader. A dash means that build did not undergo these extra tests. Each had zero word, phase, scratch and selection errors and zero Z_POW. The official resource model supplies Q and fixed T. Scores use λ_eff × Q × (fixed T + 2 × CCX/pass). The #100 build is pinned to 1,473 addresses. Variable-size races use #131 and #136.

## Continuous fits and locking

|R/B/C|Continuous mHa|Gate mHa|Stage|Locked angles|Lock e₂ mHa|
|---|---:|---:|---:|---:|---:|
|[12_111_33](receipts/12_111_33.continuous.json)|14.4098048|15.2|280|99900|21.4307214|
|[13_95_33](receipts/13_95_33.continuous.json)|16.0964275|14.0|—|—|—|
|[14_95_31](receipts/14_95_31.continuous.json)|14.6945986|13.8|—|—|—|
|[15_95_27](receipts/15_95_27.continuous.json)|13.6452797|15.2|280|106875|20.9525203|
|[15_95_29](receipts/15_95_29.continuous.json)|12.4178372|13.0|300|106875|19.8249590|

The local #04b adaptation copies the accepted line-search point and gradient into the next iteration. The supplied reference omitted those updates. Warm starts retain the best measured continuous checkpoint. Every promoted follower step requires a new raw pass. The first projection uses disjoint parity quartets for L12 or independent residues for L15. The alternate projection searches commuting rotations, bank and lane offsets and a mixed-rank code. It freezes previous endpoints.

## Raw angle words

|Table|Source|e₁ mHa|e₂ mHa|λ_eff|Pass|M16 ranks below 30|
|---|---|---:|---:|---:|---|---|
|[margin_fit1](exports/margin_fit1.npz)|#123|19.07947608|19.27092625|46.941785655|yes|—|
|[three_fit2](exports/three_fit2.npz)|#123|19.75217277|19.78987537|46.935893878|yes|B10=20, B12=20, B14=18|
|[15_95_29_base](exports/15_95_29_base.npz)|local|18.78732205|19.82495673|46.996425217|yes|—|
|[flex_15_95_29_base_b14_r20](exports/flex_15_95_29_base_b14_r20.npz)|local|19.83594237|19.81621277|46.954152998|yes|B14=20|
|[flex_margin_b14_r20](exports/flex_margin_b14_r20.npz)|local|19.83975679|19.28626653|46.959960932|yes|B14=20|
|[flex_margin_b12_r20](exports/flex_margin_b12_r20.npz)|local|19.84069296|19.58480938|46.960975183|yes|B12=20, B14=20|
|[flex_margin_b10_r22](exports/flex_margin_b10_r22.npz)|local|19.84833218|19.78931799|46.964281499|yes|B10=22, B12=20, B14=20|
|[pair111_fit1](exports/pair111_fit1.npz)|#123|19.68150319|19.90526137|46.938710797|yes|B12=20, B14=16|
|[flex_15_95_29_base_b12_r22](exports/flex_15_95_29_base_b12_r22.npz)|local|19.54028353|19.97847059|46.955971504|yes|B12=22, B14=20|
|[flex_margin_b10_r20](exports/flex_margin_b10_r20.npz)|local|19.89316110|20.04497280|46.989154130|no|B10=20, B12=20, B14=20|
|[flex_pair_b10_r22](exports/flex_pair_b10_r22.npz)|local|19.88879583|20.08550596|46.999112088|no|B10=22, B12=20, B14=16|
|[flex_15_95_29_base_b12_r20](exports/flex_15_95_29_base_b12_r20.npz)|local|19.88250772|20.11497276|46.983773239|no|B12=20, B14=20|
|[flex_margin_b14_r16](exports/flex_margin_b14_r16.npz)|local|19.88147687|20.28152815|46.986359992|no|B14=16|
|[flex_15_95_29_base_b10_r22](exports/flex_15_95_29_base_b10_r22.npz)|local|19.66158119|20.28852572|46.988367577|no|B10=22, B12=22, B14=20|
|[flex_pair_b10_r20](exports/flex_pair_b10_r20.npz)|local|19.92689282|20.29867909|46.997243049|no|B10=20, B12=20, B14=16|
|[flex_three_b8_r22](exports/flex_three_b8_r22.npz)|local|20.26904297|20.31730873|46.996022700|no|B8=22, B10=20, B12=20, B14=18|
|[flex_margin_b8_r22](exports/flex_margin_b8_r22.npz)|local|19.97047708|20.38894838|47.002766177|no|B8=22, B10=22, B12=20, B14=20|
|[flex_15_95_29_base_b10_r20](exports/flex_15_95_29_base_b10_r20.npz)|local|19.92052133|20.55838409|46.988612196|no|B10=20, B12=22, B14=20|
|[flex_15_95_29_base_b14_r16](exports/flex_15_95_29_base_b14_r16.npz)|local|19.88306532|20.76581161|46.984764836|no|B14=16|
|[15_95_27_base_repair](exports/15_95_27_base_repair.npz)|local|19.58210188|20.89958492|47.004230518|no|—|
|[flex_three_b8_r20](exports/flex_three_b8_r20.npz)|local|20.55038982|20.90811459|46.973059006|no|B8=20, B10=20, B12=20, B14=18|
|[15_95_27_base](exports/15_95_27_base.npz)|local|18.37818410|20.95251851|46.987732351|no|—|
|[flex_margin_b8_r20](exports/flex_margin_b8_r20.npz)|local|21.34752561|21.22059015|47.025956963|no|B8=20, B10=22, B12=20, B14=20|
|[12_111_33_base_repair](exports/12_111_33_base_repair.npz)|local|18.96281299|21.36587596|47.034326147|no|—|
|[12_111_33_base](exports/12_111_33_base.npz)|local|17.52841539|21.43071771|46.999966727|no|—|
|[margin_b14_m22_l15](exports/margin_b14_m22_l15.npz)|local|19.92668371|21.53014950|47.097575011|no|B14=22|
|[margin_b14_m20_l15](exports/margin_b14_m20_l15.npz)|local|21.45902366|22.20141051|47.219099104|no|B14=20|
|[margin_b14_m20_l15_snap](exports/margin_b14_m20_l15_snap.npz)|local|21.41836443|22.20141051|47.219093758|no|B14=20|
|[flex_margin_b12_r16](exports/flex_margin_b12_r16.npz)|local|22.74429801|22.79848141|47.057691205|no|B12=16, B14=20|
|[15_95_29_base_b14_m22_l15](exports/15_95_29_base_b14_m22_l15.npz)|local|20.41870832|23.66143805|47.160364449|no|B14=22|
|[15_95_29_base_b14_m22_l15_snap](exports/15_95_29_base_b14_m22_l15_snap.npz)|local|20.40064931|23.66143805|47.160553311|no|B14=22|
|[flex_15_95_29_base_b12_r16](exports/flex_15_95_29_base_b12_r16.npz)|local|22.47854053|23.75669460|47.031707906|no|B12=16, B14=20|
|[15_95_29_base_b14_m20_l15](exports/15_95_29_base_b14_m20_l15.npz)|local|20.85260382|24.23449865|47.149681533|no|B14=20|
|[15_95_29_base_b14_m20_l15_snap](exports/15_95_29_base_b14_m20_l15_snap.npz)|local|20.84162970|24.23449865|47.149775613|no|B14=20|
|[flex_pair_b10_r16](exports/flex_pair_b10_r16.npz)|local|25.05019365|23.44691682|47.055420303|no|B10=16, B12=20, B14=16|
|[margin_b14_m16_l12_snap](exports/margin_b14_m16_l12_snap.npz)|local|27.16087703|26.16713299|47.413209014|no|B14=16|
|[margin_b14_m16_l12](exports/margin_b14_m16_l12.npz)|local|27.16087705|26.16713299|47.413208696|no|B14=16|
|[flex_15_95_29_base_b10_r16](exports/flex_15_95_29_base_b10_r16.npz)|local|29.10895556|26.34801899|47.278775759|no|B10=16, B12=22, B14=20|
|[flex_margin_b10_r16](exports/flex_margin_b10_r16.npz)|local|36.21942488|22.51582295|46.971486878|no|B10=16, B12=20, B14=20|
|[three_b8_m22_l15](exports/three_b8_m22_l15.npz)|local|60.35261481|35.82060103|47.766611773|no|B8=22, B10=20, B12=20, B14=18|
|[three_b8_m20_l15](exports/three_b8_m20_l15.npz)|local|65.90564021|36.47580772|47.708811989|no|B8=20, B10=20, B12=20, B14=18|
|[15_95_29_base_b14_m16_l12](exports/15_95_29_base_b14_m16_l12.npz)|local|72.64260791|38.52159587|47.824573275|no|B14=16|

## Hardware and reproducibility

Peak worker RSS was 920,010,752 bytes. The compiler peaked at 183,001,088 bytes. Torch peak allocated and reserved were 1049.7 and 1458.0 MiB. Device readings peaked at 1628 MiB and the last reading was 0 MiB. Sampling began during Track 1A, so it can miss transients. The allocator cap was 2,800 MiB and every GPU job required at least 2,400 MiB free before launch.

See [commands](REPRODUCE.md), [hardware samples](logs/hardware.csv), [optimizer events](runs/events.jsonl) and [checksums](SHA256SUMS.txt).

A [separate raw audit](receipts/independent.json) checked all 42 exports and their hashes. The maximum absolute metric difference from the original replay was 2.78e-17. The address-dependent rank trials also preserve all earlier transition words and edges.

## Change in squared two-body error

For each fresh lock, the measured increase from the selected continuous checkpoint to the raw base was 12/111/33 251.633 mHa², 15/95/27 252.814 mHa², 15/95/29 238.826 mHa². This includes tree choice, rounding and the coefficient refit. The two B95 fits differ despite equal B. The B111 result exceeds the proposed 190 mHa² estimate. These data do not establish a law in B alone.

## Reproduction notes

The original B14 direct trials with rank 16 L12 and rank 20/22 L15 failed. Only the alternate address-dependent projections promoted extra followers. The tightest attempted third rank-20 follower on the margin branch reached 20.04497 mHa on the two-body error. The rank-22 fallback passed. The best native family remains the imported three_fit2 with a revised loader race. The remaining six passing local tables include the new base, two reductions from that base and three from the margin control.

The supplied #04b threshold of 15.2 mHa was used for both optional shapes. The 14/95/31 and 13/95/33 cold checkpoints exceeded the requested eligibility gates, so their circuit costs remain unmeasured. The frozen seven-bit tests cover a finite search and leave open the possibility of better fits.
