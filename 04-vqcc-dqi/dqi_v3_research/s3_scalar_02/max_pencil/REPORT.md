<!-- SPDX-License-Identifier: Apache-2.0 -->
# Două interpolări pentru până la șapte cadre #76

**VERIFIED, pe cuvinte.** Pot înlocui cele trei sau patru contracții superioare cu două parcurgeri ale aceluiași sufix. **PROJECTED.** Economia aritmetică brută de 672 sau 828 T dispare în mare parte la 889 Q. În modelul de mai jos, trei cadre pierd minimum 36 T, iar patru pot câștiga cel mult 96 T înainte de plata fazelor. Nu există o economie netă verificată. Cu restul #76 fix, trecerea de la 306,231705418 B sub 300 B cere o reducere de peste 6.619 T taxate pe execuție.

## Transportul

În \(F=\mathrm{GF}(4096)\), notez \(m_i=X^2+X+d_i\), \(\Delta_{ij}=d_i+d_j\), \(P_i=\prod_{j\ge i}m_j\), \(\beta_{ij}=\prod_{k\ge i,k\ne j}\Delta_{jk}^{-1}\), \(R_i=1/\beta_{ii}\). Parantezele \([\,]_i\) dau reprezentantul liniar modulo \(m_i\), iar \([X]\) extrage coeficientul lui X. Lucrez pe câte un rând. \(h_i\) este capul **după** centru. Pentru \(p<i\) definesc

\[
 X_{p,i}=\sum_{j\ge i}\frac{\beta_{ij}}{\Delta_{pj}}[A_i\eta_j]_j,\quad
 Y_{p,i}=\sum_{j\ge i}\frac{\beta_{ij}}{\Delta_{pj}}[B_i\eta_j]_j,\quad
 \sigma_i=\sum_{j\ge i}\beta_{ij}[X] [B_i\eta_j]_j .
\]

Capul normalizat este \(z_i=[B_i\eta_i]_i/R_i=h_i+[q_i X_{i,i+1}]_i\). Din \(B_i=m_iB_{i+1}+q_iA_{i+1}\) și \(A_i=m_iA_{i+1}+r_iB_i\) rezultă

\[
 Y_{p,i}=Y_{p,i+1}+(h_i+[q_i X_{p,i+1}]_p)/\Delta_{pi},\quad
 \sigma_i=\sigma_{i+1}+[X]h_i,
\]
\[
 X_{p,i}=X_{p,i+1}+[r_iY_{p,i}]_p+([X]r_i)\sigma_i .
\]

În prima relație, fracțiile simple pentru \(1/(\Delta_{ij}\Delta_{pj})\) și termenul propriu \(z_i\) anulează contribuția lui \(X_{i,i+1}\). La schimbarea locului de reducere, \([uv]_j+[uv]_p=\Delta_{pj}([X]u)([X]v)\). Corecțiile pentru \(q_i\) se anulează, cea pentru \(r_i\) rămâne.

Pentru \(b\) cadre pun \(s=b-1\). Înainte de source_return la \(s\) distribui produsele \([A_b\eta_j]_j,\ j\ge b\), în toate \(U_p=X_{p,b}\) și obțin \(z_s\). După restaurarea lui \(B_s\) distribui produsele \([B_s\eta_j]_j\) în \(V_p=Y_{p,s}+z_s/\Delta_{ps}\) și în urma fără termenul propriu. Adaug termenul propriu, apoi aplic relațiile descrescător. La retur amân contracțiile până la acest cadru, refac proiecțiile din sufix și recuperez \(h_i=z_i+[q_i X_{i,i+1}]_i\) înainte de actualizarea lui \(Y\). La rădăcină ies direct \(R_0 z_0\) și \([r_0 R_0 z_0]_0\) pentru celula fuzionată.

## De ce nu încape o singură acumulare publică

Permit schimbări de bază dependente de cadru înainte și după o adunare liniară publică în registre ocupate. În acest model, după adunare nu se recitește sufixul pentru date. Cele 865 de fire inițiale rămân ocupate. Când contribuția adunării este nulă, ieșirea trebuie să distingă toate valorile registrelor ocupate. Dacă o altă ramură solicită \(k\) cuvinte independente din aceeași adunare, fiecare intrare ocupată cere cel puțin \(4096^k\) stări distincte la tăietură, deci \(12k\) fire suplimentare. Măștile HMR nu transportă aceste valori.

* **V.** Aleg \(A_8=31+X,\ B_8=1\), toate \(r_i=0\), apoi schimb doar \(r_s\) în 1. Avem \(A_b=P_b A_8\), deci \(U=0\). Răspunsul la \(V\) trece de la zero la rang 4 pentru trei cadre și 6 pentru patru, chiar fixând urma. Minim **913 și 937 Q** pentru un rând.
* **U, patru cadre.** Aleg \(B_3=P_4\), deci \(V=0\). Fixez \(U_2,U_3\). Pentru \(q_2=1,\ q_1=1+\Delta_{01}\), perechea \((r_1,r_2)=(1,\Delta_{12})\) anulează răspunsul la \(U_0,U_1\), iar \((0,0)\) îi dă rang 4. Toți pivoții sunt regulați în ambele exemple locale. Nu presupun că martorii apar în eșantion.

La source_return, emit_prefix ocupă toate cele 24 de fire. Dacă U este consumat integral înaintea acestei tăieturi, variația ascunsă trebuie să dispară în primul caz și să rămână injectivă în al doilea. Scăzând valorile la intrarea nulă, apoi cele două ramuri, se anulează partea liniară publică și produsele identice din A. Diferența rămasă aparține spațiului generat de ieșirile operațiilor suplimentare dependente de cadru. Sunt necesare patru cuvinte de ieșire, deci minimum 168 T la tarifele de câmp, dacă acțiunile ulterioare rămân separate.

## PROJECTED, tarife și limite

Pe rând și sens plătesc \(99[2(8-b)+b+(b-1)^2]+42(b-1)\) T. Numai \(b=3,4\) bat aritmetic referința, cu 1.767 față de 1.935 și 2.205 față de 2.412 T.

Pentru spațiu redus cer reconstruirea lui V, independent de corecția de urmă, din pachete publice independente de unu sau două cuvinte, fiecare urmat de o acțiune separată de 42 sau 99 T. Fără produse comune între pachete sau rânduri. Pentru un pachet cu suport în \(l\) locuri există o proiecție nenulă pe toate, fiindcă \(l<|F|\). Forma biliniară are rang \(2l\), deci costă minimum \(84l\). Dacă toate blocurile sunt inversabile, anularea unui produs scalar prin proiecție dă minimum \(\min(99l,42(2l+1))\).

Imaginile locurilor sunt plane independente câte două pentru trei cadre, câte trei pentru patru. Un loc acoperit o singură dată fixează planul pachetului. Celelalte cer cel puțin două incidențe. Un plan fix și o dreaptă nu conțin alt plan, iar două drepte acoperă împreună cel mult unul. Dacă sunt doar plane fixate, acoperirea prin două la trei cadre cere ambele blocuri inversabile. La patru cadre cere cel puțin trei plane. Enumerările packet_floor și packet_four dau pragurile de 954 și 792 T cu acțiunile incluse.

* Trei cadre, chiar cu ambele corecții gratuite, cer \(10\cdot99+954=1944\) T pe rând și sens.
* Patru cadre păstrează patru produse A, zece acțiuni de 99 și trei corecții. La retur presupun că schimbarea bazei nu costă nimic. Rezultă minimum \(14\cdot99+126+792=2304\) T la retur și 2.472 la dus. Plafonul pe ambele rânduri este \(2(2\cdot2412-2472-2304)=96\) T.

Limitele nu acoperă distribuirea dependentă de cadru în interiorul produselor, recitirea sufixului sau fuziunea cu restaurarea sursei.

## Verificare și proveniență

[check.py](check.py) verifică blocurile 2–7, ambele rânduri și sensuri, plus 14 interfețe locale pe câte 16 coloane. Folosește portul Apache-2.0 R30 neon_bridge, ordinea originală #76, fwalk_unified, held_phase_splice, held_mask_timing, compact_finish și audit/levels.csv. [Recipisa](receipt.json) include amprentele. Au trecut 102.400 ponderate, 14 istorice și 590 dirijate. Alte 74 dirijate s-au oprit în S1. Toate cele 364 de intrări admise cu vârf intermediar nul sunt incluse. Omiterea corecției din cadrul 2 schimbă 102.975 rezultate.

Am verificat \(D'K=P_0^2N\bmod D\), capetele inverse și refacerea lui D,N din sloturi. Nu am simulat inversa celulelor finale, porțile sau plata HMR. [Predare](handoff.json) cu build=false și net_saving=null.
