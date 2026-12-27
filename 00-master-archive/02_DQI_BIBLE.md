# 02 — BIBLIA DQI (`[4095, 4025, 71]` peste $\mathrm{GF}(2^{12})$)

**Campion Certificat 3/3 (`Q = 889`):** **`306.868280121B`** (`#55-Clean`, `326,192` static T, `325,943.07` mean T/shot)  
**Public SOTA (`Q = 900`):** **`304.332B`** (`+0.83%` / **`+2,695` T/shot** diferență la `Q = 889`)  
**Formula scorului:** $\text{Score} \approx Q^2 \times \overline{T}_{\text{shot}}$ (la `Q = 889`, `1,000` T ≈ `0.9415B`; `-1` qubit ≈ `-0.690B`!).

---

## 1. Evoluția Certificată & Stiva Modulară Curentă

| Versiune / Patch | `Q` | Static T | Mean T/shot | Scor Oficial / Proiectat | Status | Locație |
|---|---:|---:|---:|---:|---|---|
| `#40` Wave 10 | 889 | 327,673 | 326,782 | `307.65B` | Certificat 3/3 | Arhivat Wave 10 |
| `#47` Wave 11 (`inv6=19` 12w) | 889 | 327,469 | 326,578.20 | `307.466B` | Certificat 3/3 (`0/307.2k` of.) | `dqi_astra_wave11_...` |
| **`#55-Clean` (CAMPION ACUM)** | **889** | **326,192** | **325,943.07** | **`306.868B` (REAL)** | **Certificat 3/3 (`0/307.2k` of.)** *(caveat: `1/512k` nativ)* | [`dqi_astra_council5_build55_q889/`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_astra_council5_build55_q889/RESULTS.md) |
| `+ #66` (`S1 Extract & Hoist`) | 889 | `-409` | `-408.94` | `306.487B` *(proj.)* | Verificat izolat (`50.5k` fixt.) | [`s1_patch.diff`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_astra66_s1_extract_hoist_q889/s1_patch.diff) |
| `+ #67` (`Terminal`) | 889 | `-172` | `-121.13` | `306.754B` *(proj.)* | Verificat izolat (`50k` + `1k` full) | [`s2_terminal_patch.diff`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_astra67_s2_synth_terminal_q889/s2_terminal_patch.diff) |
| `+ #62` (`Chien V6-coset SA`) | 889 | `-4` | `-4.0` | `-0.004B` *(proj.)* | Verificat bit-exact (`3,885/3,885`) | [`best_v6_perm.json`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/best_v6_perm.json) |
| **Cumulat `#55 + #66 + #67 + #62`** | **889** | **~325,607** | **~325,409** | **`~306.365B` *(proj.)*** | **Așteaptă `#63` (`S3` + fix singular) pt Grand-Fusion!** | — |

---

## 2. Anatomia Exactă pe Cele 9 Etape (`#55-Clean` la `Q = 889`, `326,307` raw mean T)

Din [RESULTS.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_astra67_s2_synth_terminal_q889/RESULTS.json) și Consiliul #5 ([`council_dqi_v2/`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/ROUND2_CONSENSUS_ASTRA.md)):

| Etapă | Mean T (`#55-Clean`) | Pondere | Asimetrie Retur | Status Cercetare |
|---|---:|---:|---:|---|
| `extract` + `extract_return` (**S1**) | `55,498 + 60,018 = 115,516` | **35.4%** | `+4,520` T | **`#66` a tăiat `-408.94` T** (`Hoist -84`, `Fwd chart/norm -243`, `Ret -82`) |
| `converter` + `converter_return` (**S3**) | `42,194 + 47,006 = 89,200` | **27.3%** | `+4,812` T | **ACTIV: `[Astra DQI #63]`** (atacă cele 13 grupuri S3 + gap `-4,307` T vs public + fix `1-in-512k`!) |
| `synthesis` + `synthesis_return` (**S2**) | `27,720 + 36,100 = 63,820` | **19.6%** | `+8,380` T | `#67`: rescriere paired depășește cost/lățime `889`; rămâne deschisă doar recodare radicală de `(D, N, P)` |
| `chien` | `44,014` | **13.5%** | — | **ÎNCHIS de `#62`:** limita superioară necondiționată la `W=14` e `-70` T; SA V6 a luat `-4` T |
| `terminal` + `terminal_return` | `6,389 + 7,368 = 13,757` | **4.2%** | `+979` T | **`#67` a tăiat `-121.13` T** (`13,690.5 → 13,569.4`) |

**Bug-ul singular `1-in-512k` (prioritate zero în `#63`):** `#55-Clean` a trecut `307,200/307,200` shot-uri oficiale (3/3 săruri) cu `0` erori, dar a avut `1/512,000` eroare pe un draw nativ suplimentar (`council5-55-C`, aceeași familie singulară moștenită din `#47`; `#55-Full` a avut `2` erori). Cele `5` shot-uri eșuate (`w = 31..34`) sunt capturate și date lui **`#63`** pentru fix definitiv `0/512,000`!

---

## 3. Teoreme de Obstrucție Demonstre & Uși Încă Deschise

### Închise riguros (vezi detalii & ipoteze în `05_BIBLIORAFT_ESECURI_SI_TEORII.md`):
- **Multiplicare `GF(16)`:** **exact `9` AND-uri la adâncime arbitrară** (enumerare exhaustivă, `#68`).
- **`inv6 <= 18` în `12` fire (`narrow19`):** `inverse17` cere `>= 16` fire; `10.42 miliarde` de plane AND testate (`0` soluții); `GF(4)^3 = 20` exact; ciclotomice `>= 21`; CaDiCaL SAT `C_6 M=15` UNSAT (`#62`).
- **`Chien` reordonare puncte:** peste toate `4,026!` permutările la `W = 14`, max `325` închideri (**`<= -70` T**, `#62`).
- **Rată biliniară / cache global / alți decodori:** `mul12 = 42`, `paired62 = 62`, `ext99 = 99` strânse în spațiile lor biliniare; `0/185` wide clean fits, `0/915` cache hosts (`#53`); `BM/riBM/Half-GCD`, `d >= 3`, `d = 1` Thiele, Residue direct phase, `M_Z` weight-adaptive exit, Split-Ring `Q = 877`, Dirty `Q < 889`, `Q = 900` fără S3 nou — toate închise unanim de Consiliul #5.
- **`aligned166 <= 158` (înlocuiri locale):** `645,120` înlocuiri locale excluse (`#68`).

### Singurele uși realiste rămase spre `< 304.332B` (sau `< 295B`):
1. **`[Astra DQI #63]` (ACTIV):** rescriere reală a **`S3 Converter`** (`89,200` T — public SOTA are un avantaj măsurat de `~4,300` T aici!) + fix `1-in-512k` + activare `#55-Full` (`-24.8` T).
2. **Global redesign `aligned166` / `S2` recodare `(D, N, P)`:** neexcluse global, dar necesită o schimbare completă de interfață de registre, nu patch local.
3. **Reducere `Q` sub `889` cu convertor nou:** fiecare `-1` qubit taie `-0.69B` (`-10` qubiți = `-6.9B` → `< 300B`!), dar toate cele 9 etape din `#55-Clean` au vârf exact la `889` (`#53` a eliberat `24` qubiți doar în recurența centrală S3).
