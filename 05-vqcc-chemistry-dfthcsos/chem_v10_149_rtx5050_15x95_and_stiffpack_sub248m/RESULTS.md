<!-- SPDX-License-Identifier: Apache-2.0 -->
# FeMoCo76o113e · DF-THC-SOS · V10 #149

**VERIFIED on Windows · 255,352,138.893136**. This improves the CERTIFIED #148 score of 255,449,772.34824422 by **97,633.46** points. The remaining distance to the PROJECTED 250M goal is 5,352,138.89. The gap to the supplied PROJECTED public target of 243,730,000 is 11,622,138.89. The public reference was supplied with the task and was not checked online.

[Best ZIP](best.zip) · [Results and full precision](results.json) · [Official Windows receipt](receipts/scale149.official.json) · [Native checks](receipts/scale149.compiled.json) · [Faults](receipts/scale149.native.json) · [Raw replay](receipts/scale149.raw.json) · [Checksums](SHA256SUMS.txt)

VERIFIED ZIP SHA-256 `47692476585790047387e20bdea94726f85e652a1edf11fa332f6404e1d6254e`. VERIFIED family SHA-256 `873f71f479a6f0e9d6d0dde7ccade9e83901c7c375e97fb748b5ed49f61a1b24`.

## VERIFIED circuit and chemistry

All values in this section are VERIFIED by the receipts above. The only modified numerical arrays relative to #148 are W and H2_I. The tree and every angle word match exactly. The standalone release differs in submission.npz and NOTICE. Each loader hashes identically to the corresponding #148 circuit.

The pinned #143 CLI compiled the common word table at 3616.5 CCX equivalents per pass. The schedule comparison retained the #148 family at 3596, including its 278-CCX B0. Later fits reused compilation by exact word hash. Each received fresh symbolic and native checks and an unmodified official Windows run with empty salt. The walk uses 6245 fixed Toffolis, 13437 total Toffolis and 405 qubits.

The native test ran 64 shots per address per direction on all 1,473 addresses. Every loader was within 128 qubits. Word, phase, scratch, selection and Z_POW totals were zero. Each loader rejected at least 11 mutations. Terminal selection and phase faults were rejected on all 15 loaders. The official verifier separately recorded 94,272 shots.

|VERIFIED table|e₁ mHa|e₂ mHa|λ effective|CCX/pass|Mutations|Native faults|Windows score|
|---|---:|---:|---:|---:|---:|---:|---:|
|[scale149](receipts/scale149.official.json)|19.997147180617|19.997766316955|46.922609836877|3596|165|30|255,352,138.893136|
|[floor4](receipts/floor4.official.json)|19.957919353279|19.904596470770|46.923344935793|3596|165|30|255,356,139.290412|
|[floor1](receipts/floor1.official.json)|19.986278452457|19.891272897480|46.923353472118|3596|165|30|255,356,185.744966|
|[H1fit](receipts/H1fit.official.json)|19.893271216493|19.904613839631|46.923803497367|3596|165|30|255,358,634.775617|

The [independent extraction](receipts\archive_scale149.json) reproduced the full score and circuit hash from the 19 ZIP members in a clean directory.

## VERIFIED numerical experiments

The exact topological sort used incoming mass at each Givens split as the stiffness weight. It chose the stiffest ready edge for leader batches and the softest ready edge for followers. A second construction combined the two lightest subtrees at each merge, then reversed the order to sort incoming stiffness. Both were checked in vector space before quantization.

|VERIFIED shape|Commuting Δe₁ and Δe₂ mHa|New tree max continuous vector error|Rounded new tree e₂ mHa|
|---|---:|---:|---:|
|[11/127/35](receipts/11_127_35.trees.json)|0.000000|5.55e-16|294.662461|
|[11/127/37](receipts/11_127_37.trees.json)|0.000000|4.44e-16|284.159038|

The new tree removes the original grid alignment. A host progressive lock on the 35-copy shape used a separate CPU implementation with FP32 residual updates and FP64 acceptance and retraction. The final row measurements below use the original angle-word evaluator.

|VERIFIED continuous file|e₂ mHa|λ effective|SHA-256 prefix|
|---|---:|---:|---|
|forge/inputs/CPU15.npz|12.394460750|46.994519878|`30d58a0376f0`|
|forge/runs/continuous/15_95_29.npz|12.403718803|46.976502933|`a794dae91f51`|
|forge/inputs/15_95_29.npz|12.417837211|46.963122375|`880ba904eed7`|

The unmodified vector evaluator used exact one-body eigenvectors for this continuous table. Its values do not qualify a seven-bit submission. The 15/95 lock started from the #139 fit. The CPU continuation started from the saved GPU state. Each host grid was subsequently refit jointly in W and H2_I.

## PROJECTED resource scenarios

These are PROJECTED figures only. The follower prices use the supplied #143 shape-specific synthetic schedule receipts for 1,501 addresses. The cost of the CAR5 variant can change with the concrete table and compiler search. Each projection uses the measured effective λ of the starting margin table, 405 qubits and 5,751 fixed Toffolis. A failed chemistry screen has no official score.

|PROJECTED 15/95/29 layout|Regular m20|L12 m16|CCX/pass|Illustrative score|
|---|---:|---:|---:|---:|
|H0|0|3|3895|257,433,681.42|
|H5|2|3|3815|254,391,853.71|
|H1|4|3|3735|251,350,026.00|
|H4full as implemented in #144|3|4|3680|249,258,769.45|
|H4eight|4|4|3640|247,737,855.59|

## VERIFIED low-mask audit

The initial screen measured only the mixed terms. A nonzero pure-low term kept the full L15 cost even when every complete bank had identical parity. The [#143 structure audit](receipts/structure.json) checks both terms. Labels beginning with a16, a18, a19 or a20 refer to the initial mixed-term experiment. Only the corrected runs establish the advertised mask width. The strict variants first force the pure-low syndrome to zero at a common low address, then repair each bank inside the parity kernel.

The B8scale control passed chemistry at 19.986946334 and 19.998680372 mHa. Its actual signature remains m20/L15. At an assumed 3,596 CCX per pass and its measured λ of 47.077094654, its PROJECTED score is 256,192,842.95. The table was excluded from release.

|VERIFIED partial compilation|B4|B5|B7|B8|e₁ mHa|e₂ mHa|
|---|---:|---:|---:|---:|---:|---:|
|[L14 m20](compiled/strictC14/compile_manifest.json)|219|219|219|219|81.411452059|24.204788630|
|[L13 m20](compiled/strictC13/compile_manifest.json)|208|208|208|208|184.891490766|37.753582188|

Each of these eight isolated loaders passed 64 shots per address per direction and rejected at least 11 mutations. Both tables failed raw chemistry and have no submission score. The m16 L14 and L13 variants and the m22 L14 test were also confirmed by direct inspection of the angle words.

## VERIFIED endpoint summary

The 15/95/29 continuous error fell from 12.417837 to 12.403719 mHa on the RTX and then to 12.394461 mHa on CPU. The short CPU lock and weight refit finished at 29.278057 mHa. For the follower search, the previously passing margin_fit1 and its joint refit remained the stronger starting points. The lock did not achieve the requested 17.8 mHa base.

|VERIFIED endpoint|e₁ mHa|e₂ mHa|λ effective|
|---|---:|---:|---:|
|[New sorted tree after CPU lock](receipts/host11_127_35_1.raw.json)|12.223119043|29.513496429|47.163244966|
|[New 15/95/29 after CPU lock](receipts/hostCPU15_1.raw.json)|19.105882051|29.278057067|47.250808574|
|[H0](receipts/15_95_29__H0__scale__scale3.raw.json)|19.971377880|20.238158420|47.016537161|
|[H5](receipts/15_95_29__H5__scale__scale3.raw.json)|19.985598289|20.970465119|47.018447824|
|[H1](receipts/15_95_29__H1__coupled0.raw.json)|26.928777153|24.389211353|46.963479595|
|[H1 with relax](receipts/15_95_29_H1_relax__step0.raw.json)|19.463030373|23.637747074|46.953002153|
|[H1 m22](receipts/11_127_35__H1safe__scale__scale3.raw.json)|19.972877258|20.259644737|47.054066074|
|[Corrected B8 L14 m20 after refit](receipts/strictB8ref_fit2.raw.json)|20.069539272|20.122025344|47.083582110|

All searches are finite. A chemistry miss rules out the measured endpoint only. The new high-margin GPU base and the requested device-wide zero reading remain unverified because a different compute process occupied the device.

## VERIFIED search coverage and limits

The first bank sweep used the supplied margin_fit1 table. The second sweep used the new joint refit and a different price98 placement seed. H4eight implements the requested four regular plus four L12 transitions. The inherited H4full design has three regular plus four L12 transitions. Screen rows reflect a bounded discrete search. Full searches add one-body recovery, joint optimization and relax or regrow steps. A failed screen only rules out that specific table.

For the H1 variants, each edit was constrained to a kernel of the existing parity map. Additional check bits lower the rank. The L14 variant fixes parity across each complete bank. L13 fixes both the even and odd subgroups. The corrected script confirms mixed rank and active low masks after each change. These changes caused significant one-body distortion. The W/H2_I refits and all passing endpoints were checked independently.

VERIFIED per-worker peak working set was 1,029,885,952 bytes. The workers ran concurrently. This is a per-process figure. CUDA TF32 was disabled for matmul and cuDNN. The PyTorch allocator had a 1,550 MiB cap. Its peak reserved and allocated bytes were 478,150,656 and 445,177,344. The maximum total device reading, including other processes, was 7,890 MiB. The WDDM readings do not establish an exact process-level driver peak. See [device samples](logs/device.csv) and [worker records](forge/runs/events.jsonl).

VERIFIED exit observation recorded 7,890 MiB device-wide, with a visible compute process count of 1. Our CUDA workers exited. The external allocation prevented a zero-device reading.

VERIFIED RTX continuation time was 72.3 seconds. The RTX run was interrupted by competing device use. The full requested GPU budget and GPU locking schedule are incomplete. A CPU fallback continued from the saved state. No external process was changed.

No WSL invocation, Kaggle submission, or external upload was made in this work. The baseline certification is inherited. All new submission scores are local Windows verifications.

## VERIFIED raw FCIDUMP replay

FCIDUMP SHA-256 `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`. Each distinct row links to an independent receipt from the original evaluate_dfthc_angle_words. Pass requires both errors at most 20 mHa, E_gap above 3.914898 Ha, Lambda above 49 and the domain flag true. 15 of 128 distinct numerical tables pass, including imported controls. The data file contains the exact values, per-table hashes and paths.

|VERIFIED table|Shape|e₁ mHa|e₂ mHa|E_gap|Lambda|λ effective|Domain|Chemistry|
|---|---|---:|---:|---:|---:|---:|---|---|
|[11_127_35__H1-exact__screen](receipts/11_127_35__H1-exact__screen.raw.json)|11/127/35|62.088270376|22.530227206|3.914912000000|287.333416506|47.269901043|True|FAIL|
|[11_127_35__H10__screen](receipts/11_127_35__H10__screen.raw.json)|11/127/35|87.343975336|25.077077743|3.914912000000|287.659867506|47.296930117|True|FAIL|
|[11_127_35__H1safe__coupled0](receipts/11_127_35__H1safe__coupled0.raw.json)|11/127/35|29.290476666|21.535460167|3.914912000000|283.431844600|46.945659259|True|FAIL|
|[11_127_35__H1safe__scale__scale3](receipts/11_127_35__H1safe__scale__scale3.raw.json)|11/127/35|19.972877258|20.259644737|3.914904000001|284.733879483|47.054066074|True|FAIL|
|[11_127_35__H1safe__screen](receipts/11_127_35__H1safe__screen.raw.json)|11/127/35|56.258207488|21.633847855|3.914912000000|287.169318191|47.256308401|True|FAIL|
|[11_127_35__H2B3__coupled0](receipts/11_127_35__H2B3__coupled0.raw.json)|11/127/35|29.834033918|23.547229244|3.914912000000|283.653145219|46.964110426|True|FAIL|
|[11_127_35__H2B3__screen](receipts/11_127_35__H2B3__screen.raw.json)|11/127/35|69.081730426|23.245867671|3.914912000000|287.432775019|47.278129238|True|FAIL|
|[11_127_35__H4eight__screen](receipts/11_127_35__H4eight__screen.raw.json)|11/127/35|80.030261443|25.161458029|3.914912000000|287.594922393|47.291554105|True|FAIL|
|[11_127_35__H9__screen](receipts/11_127_35__H9__screen.raw.json)|11/127/35|99.238083786|28.458337714|3.914912000000|288.472909565|47.364180292|True|FAIL|
|[11_127_35_H1safe_joint__step4](receipts/11_127_35_H1safe_joint__step4.raw.json)|11/127/35|19.497204309|20.671766336|3.914912000000|284.372059117|47.024000653|True|FAIL|
|[11_127_35_H1safe_regrow__step1](receipts/11_127_35_H1safe_regrow__step1.raw.json)|11/127/35|19.967545259|20.528636487|3.914912000000|284.998859339|47.076155035|True|FAIL|
|[11_127_35_H1safe_relax__step2](receipts/11_127_35_H1safe_relax__step2.raw.json)|11/127/35|19.833905926|20.263979888|3.914912000000|284.745454133|47.055076822|True|FAIL|
|[11_127_35_H2B3_regrow__step1](receipts/11_127_35_H2B3_regrow__step1.raw.json)|11/127/35|20.456480431|22.635371683|3.914912000000|286.006205304|47.159852783|True|FAIL|
|[11_127_35_H2B3_relax__step0](receipts/11_127_35_H2B3_relax__step0.raw.json)|11/127/35|20.076088971|23.043144593|3.914912000000|283.457495111|46.947798268|True|FAIL|
|[11_127_37__H10__screen](receipts/11_127_37__H10__screen.raw.json)|11/127/37|59.426287698|19.793640061|3.914912000000|287.203452119|47.259136115|True|FAIL|
|[11_127_37__H4eight__screen](receipts/11_127_37__H4eight__screen.raw.json)|11/127/37|70.694427073|21.203915126|3.914912000000|287.454159141|47.279899938|True|FAIL|
|[11_127_37__H9__screen](receipts/11_127_37__H9__screen.raw.json)|11/127/37|77.508208427|21.597305689|3.914912000000|287.353601715|47.271572760|True|FAIL|
|[15_95_29__H0-polish__screen](receipts/15_95_29__H0-polish__screen.raw.json)|15/95/29|40.576445073|20.782580181|3.914912000000|284.841923685|47.063102260|True|FAIL|
|[15_95_29__H0__coupled0](receipts/15_95_29__H0__coupled0.raw.json)|15/95/29|22.334151237|21.200268886|3.914912000000|283.426247241|46.945192479|True|FAIL|
|[15_95_29__H0__scale__scale3](receipts/15_95_29__H0__scale__scale3.raw.json)|15/95/29|19.971377880|20.238158420|3.914903999997|284.282991354|47.016537161|True|FAIL|
|[15_95_29__H0__screen](receipts/15_95_29__H0__screen.raw.json)|15/95/29|40.709202599|20.740206682|3.914912000000|285.399021589|47.109421275|True|FAIL|
|[15_95_29__H1-polish__screen](receipts/15_95_29__H1-polish__screen.raw.json)|15/95/29|60.233340859|23.590848988|3.914912000000|285.310412610|47.102057069|True|FAIL|
|[15_95_29__H1__coupled0](receipts/15_95_29__H1__coupled0.raw.json)|15/95/29|26.928777153|24.389211353|3.914912000000|283.645577688|46.963479595|True|FAIL|
|[15_95_29__H1__screen](receipts/15_95_29__H1__screen.raw.json)|15/95/29|57.515584696|23.546651607|3.914912000000|285.864667116|47.148101715|True|FAIL|
|[15_95_29__H4eight-polish__screen](receipts/15_95_29__H4eight-polish__screen.raw.json)|15/95/29|75.432974803|26.567793778|3.914912000000|285.778092649|47.140912513|True|FAIL|
|[15_95_29__H4eight__screen](receipts/15_95_29__H4eight__screen.raw.json)|15/95/29|76.005219381|26.549323660|3.914912000000|286.222681370|47.177819831|True|FAIL|
|[15_95_29__H4full-polish__screen](receipts/15_95_29__H4full-polish__screen.raw.json)|15/95/29|65.456217675|24.626798684|3.914912000000|285.435902992|47.112486113|True|FAIL|
|[15_95_29__H4full__screen](receipts/15_95_29__H4full__screen.raw.json)|15/95/29|65.794792716|24.691928215|3.914912000000|285.912871725|47.152104184|True|FAIL|
|[15_95_29__H5-polish__screen](receipts/15_95_29__H5-polish__screen.raw.json)|15/95/29|47.199598201|21.694684339|3.914912000000|285.040431758|47.079612122|True|FAIL|
|[15_95_29__H5__coupled0](receipts/15_95_29__H5__coupled0.raw.json)|15/95/29|25.134510076|22.263026910|3.914912000000|283.516748364|46.952739055|True|FAIL|
|[15_95_29__H5__scale__scale3](receipts/15_95_29__H5__scale__scale3.raw.json)|15/95/29|19.985598289|20.970465119|3.914903999997|284.305938164|47.018447824|True|FAIL|
|[15_95_29__H5__screen](receipts/15_95_29__H5__screen.raw.json)|15/95/29|46.901950127|21.642337688|3.914912000000|285.556983520|47.122546482|True|FAIL|
|[15_95_29_H0_joint__step5](receipts/15_95_29_H0_joint__step5.raw.json)|15/95/29|19.714486839|20.361743507|3.914912000000|284.427063098|47.028579704|True|FAIL|
|[15_95_29_H0_regrow__step1](receipts/15_95_29_H0_regrow__step1.raw.json)|15/95/29|19.876639131|20.278655354|3.914912000000|284.295407256|47.017618685|True|FAIL|
|[15_95_29_H0_relax__step2](receipts/15_95_29_H0_relax__step2.raw.json)|15/95/29|19.832861733|20.244459657|3.914912000000|284.292652261|47.017389291|True|FAIL|
|[15_95_29_H1_regrow__step1](receipts/15_95_29_H1_regrow__step1.raw.json)|15/95/29|21.506684819|23.195051022|3.914912000000|285.019234273|47.077849409|True|FAIL|
|[15_95_29_H1_relax__step0](receipts/15_95_29_H1_relax__step0.raw.json)|15/95/29|19.463030373|23.637747074|3.914912000000|283.519903783|46.953002153|True|FAIL|
|[15_95_29_H5_joint__step5](receipts/15_95_29_H5_joint__step5.raw.json)|15/95/29|19.712748530|21.150776570|3.914912000000|284.465879753|47.031810900|True|FAIL|
|[15_95_29_H5_regrow__step1](receipts/15_95_29_H5_regrow__step1.raw.json)|15/95/29|20.104587427|20.923405149|3.914912000000|284.285724349|47.016812433|True|FAIL|
|[15_95_29_H5_relax__step2](receipts/15_95_29_H5_relax__step2.raw.json)|15/95/29|19.842357836|20.977094366|3.914912000000|284.306035637|47.018503647|True|FAIL|
|[a16_13_915_8_b8](receipts/a16_13_915_8_b8.raw.json)|11/127/35|113.402418919|27.988655143|3.945932908646|283.200843197|47.110642824|True|FAIL|
|[a16_14_913_8_b8](receipts/a16_14_913_8_b8.raw.json)|11/127/35|119.454274083|29.245319012|3.952097051308|283.207007339|47.147683783|True|FAIL|
|[a18_15_901_8_b8](receipts/a18_15_901_8_b8.raw.json)|11/127/35|69.488596568|22.959460209|3.935170853787|283.190081142|47.045904573|True|FAIL|
|[a18_15_903_7_b7](receipts/a18_15_903_7_b7.raw.json)|11/127/35|83.256518346|24.885486106|3.946583561628|283.201493850|47.114554001|True|FAIL|
|[a18_15_905_5_b5](receipts/a18_15_905_5_b5.raw.json)|11/127/35|87.613544669|25.491945143|3.939984502966|283.194894791|47.074871383|True|FAIL|
|[a18_15_907_4_b4](receipts/a18_15_907_4_b4.raw.json)|11/127/35|75.529523394|23.754865592|3.934198226107|283.189108514|47.040049544|True|FAIL|
|[a19_15_909_8_b8](receipts/a19_15_909_8_b8.raw.json)|11/127/35|53.558621122|21.612820124|3.927545305516|283.182455594|46.999981234|True|FAIL|
|[a19_15_911_5_b5](receipts/a19_15_911_5_b5.raw.json)|11/127/35|51.493482838|21.439793478|3.924574529792|283.179484818|46.982078516|True|FAIL|
|[a20_13_94_8_7_5_4_b4](receipts/a20_13_94_8_7_5_4_b4.raw.json)|11/127/35|170.617983887|36.510663566|3.975923543603|283.230833832|47.290594340|True|FAIL|
|[a20_13_94_8_7_5_4_b5](receipts/a20_13_94_8_7_5_4_b5.raw.json)|11/127/35|146.608304333|32.982715204|3.961472282648|283.216382571|47.203966321|True|FAIL|
|[a20_13_94_8_7_5_4_b7](receipts/a20_13_94_8_7_5_4_b7.raw.json)|11/127/35|113.120532133|28.069527419|3.948628938928|283.203539227|47.126847027|True|FAIL|
|[a20_13_94_8_7_5_4_b8](receipts/a20_13_94_8_7_5_4_b8.raw.json)|11/127/35|63.245126391|22.622304561|3.923827290440|283.178737579|46.977574401|True|FAIL|
|[a20_14_94_8_7_5_4_b4](receipts/a20_14_94_8_7_5_4_b4.raw.json)|11/127/35|74.044661455|23.378758726|3.924251567867|283.179161856|46.980131858|True|FAIL|
|[a20_14_94_8_7_5_4_b5](receipts/a20_14_94_8_7_5_4_b5.raw.json)|11/127/35|63.242273296|22.461365972|3.920641842680|283.175552131|46.958368845|True|FAIL|
|[a20_14_94_8_7_5_4_b7](receipts/a20_14_94_8_7_5_4_b7.raw.json)|11/127/35|51.443224353|21.466086600|3.924098164676|283.179008453|46.979207191|True|FAIL|
|[a20_14_94_8_7_5_4_b7_fit0](receipts/a20_14_94_8_7_5_4_b7_fit0.raw.json)|11/127/35|42.070685843|38.346884204|3.914912000000|307.666985490|48.924961022|True|FAIL|
|[a20_14_94_8_7_5_4_b8](receipts/a20_14_94_8_7_5_4_b8.raw.json)|11/127/35|33.672183987|20.354107581|3.916796645299|283.171706933|46.935175376|True|FAIL|
|[a20_14_94_8_7_5_4_b8_fit0](receipts/a20_14_94_8_7_5_4_b8_fit0.raw.json)|11/127/35|28.379197058|24.131074284|3.914912000000|291.598410381|47.621819537|True|FAIL|
|[anchor](receipts/anchor.raw.json)|11/127/35|19.992571450|19.973208314|3.914904000001|283.371158723|46.940550617|True|PASS|
|[B8edge0](receipts/B8edge0.raw.json)|11/127/35|19.917660748|20.015561015|3.914898600000|285.022005834|47.077999874|True|FAIL|
|[B8edge1](receipts/B8edge1.raw.json)|11/127/35|19.934080999|20.007677504|3.914898599996|285.013893374|47.077325256|True|FAIL|
|[B8edge2](receipts/B8edge2.raw.json)|11/127/35|19.939606834|20.004475880|3.914898599996|284.785059121|47.058291803|True|FAIL|
|[B8edge3](receipts/B8edge3.raw.json)|11/127/35|19.900204228|20.014633092|3.914898600000|284.394249397|47.025768113|True|FAIL|
|[B8edge4](receipts/B8edge4.raw.json)|11/127/35|19.933888941|20.030036949|3.914898600000|283.769745906|46.973749381|True|FAIL|
|[b8rescue_fit0](receipts/b8rescue_fit0.raw.json)|11/127/35|20.050809874|20.024594621|3.914911999997|284.643594544|47.046601493|True|FAIL|
|[b8rescue_fit1](receipts/b8rescue_fit1.raw.json)|11/127/35|20.062523230|19.993647484|3.914912000000|284.942054473|47.071430834|True|FAIL|
|[b8rescue_fit2](receipts/b8rescue_fit2.raw.json)|11/127/35|20.042246954|19.989608331|3.914912000000|285.026206207|47.078429180|True|FAIL|
|[B8scale](receipts/B8scale.raw.json)|11/127/35|19.986946334|19.998680372|3.914898600000|285.011120357|47.077094654|True|PASS|
|[comm35](receipts/comm35.raw.json)|11/127/35|17.828345358|17.201343303|3.924854093242|283.174210709|46.983299590|True|PASS|
|[comm37](receipts/comm37.raw.json)|11/127/37|16.914995418|15.961994260|3.920083313944|283.141327323|46.952189856|True|PASS|
|[floor0](receipts/floor0.raw.json)|11/127/35|20.060108472|19.898624121|3.914898600000|283.163951556|46.923233946|True|FAIL|
|[floor1](receipts/floor1.raw.json)|11/127/35|19.986278452|19.891272897|3.914898600000|283.165384171|46.923353472|True|PASS|
|[floor2](receipts/floor2.raw.json)|11/127/35|20.035642460|19.893519086|3.914898600000|283.163233190|46.923174012|True|FAIL|
|[floor3](receipts/floor3.raw.json)|11/127/35|20.008862898|19.890929307|3.914898600000|283.163898428|46.923229514|True|FAIL|
|[floor4](receipts/floor4.raw.json)|11/127/35|19.957919353|19.904596471|3.914898600000|283.165281856|46.923344936|True|PASS|
|[H1_m18](receipts/H1_m18.raw.json)|11/127/35|19.988328324|20.492576090|3.914904000001|284.083416988|46.999916358|True|FAIL|
|[H1_m18_fit0](receipts/H1_m18_fit0.raw.json)|11/127/35|20.008171831|20.465297010|3.914912000000|284.585945721|47.041804088|True|FAIL|
|[H1_m18_fit1](receipts/H1_m18_fit1.raw.json)|11/127/35|20.014211905|20.453960033|3.914912000000|285.189802424|47.092031424|True|FAIL|
|[H1_m18_fit2](receipts/H1_m18_fit2.raw.json)|11/127/35|20.012448807|20.451428492|3.914912000000|285.078291738|47.082760269|True|FAIL|
|[H1fit](receipts/H1fit.raw.json)|11/127/35|19.893271216|19.904613840|3.914912000000|283.169822288|46.923803497|True|PASS|
|[H2B3](receipts/H2B3.raw.json)|11/127/35|19.995641969|20.489152337|3.914904000001|284.749869487|47.055396426|True|FAIL|
|[H2B3_fit0](receipts/H2B3_fit0.raw.json)|11/127/35|20.017774729|20.479483542|3.914911999997|284.588382320|47.042006867|True|FAIL|
|[H2B3_fit1](receipts/H2B3_fit1.raw.json)|11/127/35|20.025370114|20.470398520|3.914912000000|285.188579604|47.091929767|True|FAIL|
|[H2B3_fit2](receipts/H2B3_fit2.raw.json)|11/127/35|20.023740889|20.469953910|3.914912000000|285.121850560|47.086382028|True|FAIL|
|[H4full](receipts/H4full.raw.json)|11/127/35|19.981428720|20.822328235|3.914904000001|284.438013193|47.029443521|True|FAIL|
|[H4full_fit0](receipts/H4full_fit0.raw.json)|11/127/35|19.972531132|20.763288462|3.914912000000|284.675361674|47.049244873|True|FAIL|
|[H4full_fit1](receipts/H4full_fit1.raw.json)|11/127/35|19.994368102|20.725856830|3.914911999997|285.147772677|47.088537226|True|FAIL|
|[H4full_fit2](receipts/H4full_fit2.raw.json)|11/127/35|20.000210261|20.710707887|3.914912000000|285.078279767|47.082759274|True|FAIL|
|[host11_127_35_0](receipts/host11_127_35_0.raw.json)|11/127/35|11.990624599|29.516343393|3.914912000000|286.272889235|47.181985998|True|FAIL|
|[host11_127_35_1](receipts/host11_127_35_1.raw.json)|11/127/35|12.223119043|29.513496429|3.914912000000|286.047069734|47.163244966|True|FAIL|
|[hostCPU15_0](receipts/hostCPU15_0.raw.json)|15/95/29|18.378301732|29.283149088|3.914912000000|287.322019176|47.268957102|True|FAIL|
|[hostCPU15_1](receipts/hostCPU15_1.raw.json)|15/95/29|19.105882051|29.278057067|3.914912000000|287.102934475|47.250808574|True|FAIL|
|[margin](receipts/margin.raw.json)|15/95/29|19.079476080|19.270926252|3.914912000000|283.385396205|46.941785655|True|PASS|
|[margin_fit1_fit0](receipts/margin_fit1_fit0.raw.json)|15/95/29|19.307501451|19.238118563|3.914912000000|284.015556075|46.994311160|True|PASS|
|[margin_fit1_fit1](receipts/margin_fit1_fit1.raw.json)|15/95/29|19.747990519|19.234610128|3.914912000000|284.263492421|47.014961228|True|PASS|
|[margin_fit1_fit2](receipts/margin_fit1_fit2.raw.json)|15/95/29|19.747991873|19.234609750|3.914912000000|284.251992369|47.014003615|True|PASS|
|[old15](receipts/old15.raw.json)|15/95/29|18.787322051|19.824956732|3.925907283861|283.256400411|46.996425217|True|PASS|
|[rescue_a20_14_94_8_7_5_4_b8__step0](receipts/rescue_a20_14_94_8_7_5_4_b8__step0.raw.json)|11/127/35|19.785845065|20.211205400|3.914912000000|284.431490539|47.028948266|True|FAIL|
|[rescue_a20_14_94_8_7_5_4_b8__step1](receipts/rescue_a20_14_94_8_7_5_4_b8__step1.raw.json)|11/127/35|22.593409630|21.899346161|3.914912000000|289.288632508|47.431556392|True|FAIL|
|[rescue_a20_14_94_8_7_5_4_b8__step2](receipts/rescue_a20_14_94_8_7_5_4_b8__step2.raw.json)|11/127/35|24.584605389|23.540682540|3.914912000000|292.579931766|47.702440563|True|FAIL|
|[rescue_H1_m18__step0](receipts/rescue_H1_m18__step0.raw.json)|11/127/35|20.450742694|20.783819704|3.914912000000|284.965163653|47.073352776|True|FAIL|
|[rescue_H1_m18__step1](receipts/rescue_H1_m18__step1.raw.json)|11/127/35|24.902586328|24.234090184|3.914911999997|292.260161684|47.676189993|True|FAIL|
|[rescue_H2B3__step0](receipts/rescue_H2B3__step0.raw.json)|11/127/35|20.558109695|20.846858869|3.914912000000|284.864585543|47.064987333|True|FAIL|
|[rescue_H2B3__step1](receipts/rescue_H2B3__step1.raw.json)|11/127/35|26.070142067|24.266436565|3.914912000000|292.283614450|47.678115769|True|FAIL|
|[rescue_H4full__step0](receipts/rescue_H4full__step0.raw.json)|11/127/35|20.749280786|21.139283463|3.914912000000|285.453339398|47.113935006|True|FAIL|
|[rescue_H4full__step1](receipts/rescue_H4full__step1.raw.json)|11/127/35|25.495986916|25.134437307|3.914912000000|293.644001492|47.789688369|True|FAIL|
|[rescue_strict20_14_94_8_7_5_4_b8__step0](receipts/rescue_strict20_14_94_8_7_5_4_b8__step0.raw.json)|11/127/35|20.025990486|20.385176339|3.914912000000|284.884313811|47.066628321|True|FAIL|
|[rescue_strict20_14_94_8_7_5_4_b8__step1](receipts/rescue_strict20_14_94_8_7_5_4_b8__step1.raw.json)|11/127/35|22.823357878|21.954848209|3.914912000000|289.009042387|47.408473930|True|FAIL|
|[rescue_strict20_14_94_8_7_5_4_b8__step2](receipts/rescue_strict20_14_94_8_7_5_4_b8__step2.raw.json)|11/127/35|25.007033748|24.090290055|3.914912000000|292.548959954|47.699898657|True|FAIL|
|[scale149](receipts/scale149.raw.json)|11/127/35|19.997147181|19.997766317|3.914898600000|283.156471147|46.922609837|True|PASS|
|[sorted35](receipts/sorted35.raw.json)|11/127/35|1345.486473547|294.662460918|6.717293292160|285.966649907|61.617543681|True|FAIL|
|[sorted37](receipts/sorted37.raw.json)|11/127/37|1422.530153159|284.159038246|7.275793481749|286.497037490|64.156444610|True|FAIL|
|[source35](receipts/source35.raw.json)|11/127/35|17.828345358|17.201343303|3.924854093242|283.174210709|46.983299590|True|PASS|
|[source37](receipts/source37.raw.json)|11/127/37|16.914995418|15.961994260|3.920083313944|283.141327323|46.952189856|True|PASS|
|[strict16_13_915_8_b8](receipts/strict16_13_915_8_b8.raw.json)|11/127/35|113.463328721|28.130533024|3.954890928198|283.209801216|47.164463158|True|FAIL|
|[strict16_14_913_8_b8](receipts/strict16_14_913_8_b8.raw.json)|11/127/35|118.337859377|29.304532077|3.950241167760|283.205151456|47.136534568|True|FAIL|
|[strict20_13_94_8_7_5_4_b4](receipts/strict20_13_94_8_7_5_4_b4.raw.json)|11/127/35|184.891490766|37.753582188|3.985114309067|283.240024597|47.345608178|True|FAIL|
|[strict20_13_94_8_7_5_4_b5](receipts/strict20_13_94_8_7_5_4_b5.raw.json)|11/127/35|150.108975913|33.252760345|3.956292062579|283.211202351|47.172875860|True|FAIL|
|[strict20_13_94_8_7_5_4_b7](receipts/strict20_13_94_8_7_5_4_b7.raw.json)|11/127/35|117.502232712|28.308752355|3.937415376749|283.192325665|47.059413463|True|FAIL|
|[strict20_13_94_8_7_5_4_b8](receipts/strict20_13_94_8_7_5_4_b8.raw.json)|11/127/35|69.362304077|22.863319146|3.929796813580|283.184707102|47.013545030|True|FAIL|
|[strict20_14_94_8_7_5_4_b4](receipts/strict20_14_94_8_7_5_4_b4.raw.json)|11/127/35|81.411452059|24.204788630|3.935316452207|283.190226740|47.046780987|True|FAIL|
|[strict20_14_94_8_7_5_4_b5](receipts/strict20_14_94_8_7_5_4_b5.raw.json)|11/127/35|71.324673431|23.165079953|3.932024571310|283.186934859|47.026962001|True|FAIL|
|[strict20_14_94_8_7_5_4_b7](receipts/strict20_14_94_8_7_5_4_b7.raw.json)|11/127/35|58.780672942|22.059495201|3.928311353298|283.183221641|47.004596575|True|FAIL|
|[strict20_14_94_8_7_5_4_b8](receipts/strict20_14_94_8_7_5_4_b8.raw.json)|11/127/35|36.158098664|20.497909165|3.923138999107|283.178049287|46.973425233|True|FAIL|
|[strict22_14_94_8_b8](receipts/strict22_14_94_8_b8.raw.json)|11/127/35|35.564288666|20.456931403|3.921417992860|283.176328281|46.963049078|True|FAIL|
|[strictB8ref_fit0](receipts/strictB8ref_fit0.raw.json)|11/127/35|20.098045241|20.159863823|3.914911999997|284.774557323|47.057498101|True|FAIL|
|[strictB8ref_fit1](receipts/strictB8ref_fit1.raw.json)|11/127/35|20.103006476|20.122281578|3.914912000000|285.232038348|47.095542501|True|FAIL|
|[strictB8ref_fit2](receipts/strictB8ref_fit2.raw.json)|11/127/35|20.069539272|20.122025344|3.914912000000|285.088175705|47.083582110|True|FAIL|
