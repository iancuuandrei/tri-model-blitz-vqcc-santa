# VQCC | Is the 33.95316 decoder safer? Eight extra test draws

**What this version is.** A short selector written for this notebook. It takes finished circuits from several public archives, runs the official verifiers on them and keeps the cheapest part that passes. The circuits themselves belong to their authors.

| Part | Where it comes from |
|---|---|
| DQI decoder | [Svanik Kolli, OpenSalt VQCC](https://www.kaggle.com/code/svanikkolli/opensalt-vqcc?scriptVersionId=387959405), built on Vladislav Lavrentev's V23 decoder, Atakan Aldemir's hybrid and Maoxin123's M15 and M28 |
| Inverse square root | [Kaliden Aiarys, Phase Blocks and DQI Sensitivity](https://www.kaggle.com/code/kalidenaiarys/vqcc-33-94667-phase-blocks-and-dqi-sensitivity?scriptVersionId=387769943), refined from lijiancheng123's circuit |
| Chemistry loaders | [Vladislav Lavrentev, 15 Loaders](https://www.kaggle.com/code/lightningv08/33-94229-15-loaders-6-fewer-toffolis?scriptVersionId=387049958) and Moran Zavdi |
| Archive for the other parts | [alexchilton](https://www.kaggle.com/code/alexchilton/33-95-lb-which-circuits-survive-private-salt?scriptVersionId=387872794) |

Earlier versions of this notebook also built on Roman M (helloromiro), Kydyrbek Kozykorpesh, Areeb Ali, wellkilo and Syed Asad Ali.

**Decoder.** This is a cheaper decoder design that lost on the public draw in its first file: that file scored 33.85737. OpenSalt re-saved the circuit as a new file, which gives it a new test draw, and that draw was clean: 33.95316. The board gain is therefore partly luck of the draw, and the private board will draw again. So section 5 runs the official verifier on the same eight salts that V31 and V37 used for three other decoders. There, M15 made 8 value errors in total, the first M15 + M28 hybrid 7, and the V33 decoder 7.

| Version | Our step | Public score |
|---|---|---|
| V28 | kozykappa base + areebbb's inverse + ozertuu's table | 33.88501 |
| V29 | same base + lijiancheng123's inverse | 33.91788 |
| V30 | Vladislav Lavrentev's base, decoder check | 33.94229 |
| V31 | two decoders compared on eight salts | 33.94354 |
| V32 | whole chemistry bundles compared (loaders and table together) | 33.94354 |
| V33 | newer decoder + the same selector | 33.94667 |
| V34 | six-wire cached decoder | 33.89501 |
| V35 | back to the V33 decoder, cheaper parts around it | 33.94667 |
| V36 | reset-reuse decoder | 33.78209 |
| V37 | back to the V33 decoder, eight-salt error study | 33.94667 |
| V38 | OpenSalt decoder + cheaper inverse | pending |
| V39 | same circuits, eight-salt error study | same archive as V38 |


## 1 · Collect the public archives

## 2 · Confirm the decoder

Official DQI verifier, 102,400 shots, default draw.

## 3 · Inverse square root

Every different public inverse gets one shot per input. If one looks cheaper, the full official run (200,540,928 shots) decides.

## 4 · Chemistry bundles

The loaders and the coefficient table are fitted together, so they are compared and swapped as one bundle with the official `dfthcsos/verify.py`.

#### 5 · Decoder errors on eight extra salts

Each run is the official DQI verifier with 102,400 shots and its own salt. The private board uses a salt nobody knows, so the error rate matters more than one clean draw.