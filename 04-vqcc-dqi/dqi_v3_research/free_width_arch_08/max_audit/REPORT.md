<!-- SPDX-License-Identifier: Apache-2.0 -->
# Audit independent al decoderului DQI

**Verdict · build=false, net_saving=null.** Prefixul 0→9 cu control dat trece. Eliminarea gradului din reprezentarea intercalată a traseului mixt produce o coliziune exactă. [Implementarea pe cuvinte](../../free_width_arch_07/chair/chain.py) păstrează gradul separat și evită coliziunea. Am testat o codare reversibilă a acestuia în cele 71 de cuvinte. Costul ei pe porți rămâne necunoscut.

## Două intrări legale, aceeași stare fără grad

Numerotăm momentele de la zero. Cele două intrări au 1 exact la indicii {17,35,44,53}, respectiv {8,35,44,53}. Pentru fiecare șir de perioadă 63 am calculat wₓ=Σⱼ Sⱼ x⁻ʲ pe subgrupul x⁶³=1, j=0…62. Fiecare are 27 de ponderi nenule. Din eₓ=wₓ/x am regenerat toate cele 70 de momente. [Datele complete](receipt.json) includ pozițiile și etichetele.

După procesarea ramurii oprite, primul caz așteaptă saltul 18 la gradul 0. Al doilea a făcut saltul 9 și are A=1, B=z⁸. În ordinea [ag.encode](../../free_width_arch_03/astra_gauge/check.py), ambele au 1 exact în cuvintele 0,18,36,45,54. Coincid **toate cele 71 de cuvinte**, inclusiv sufixul, la pragurile 9,11,13,15,17. Ambele au c₉=0 și pachet nul. La 17→19, aceleași patru momente (0,1,0,0) trebuie să conducă la gradele 18 și 9. Nicio funcție numai de aceste registre nu poate da ambele rezultate.

**Remediu verificat pe cuvinte.** La pragul k și gradul m, primele h=k−m cuvinte din reziduu sunt zero, altfel mai exista un avans permis. Rotim la dreapta cu h prefixul de 1+2m+h cuvinte. Primul nenul devine scara A₀ la indicele h. Deducem m=k−h și rotim invers. Cazurile m=k rămân intacte. Rotațiile condiționate și curățarea indicatorilor cer porți. Adăugarea unui contor de șase biți peste vârful local ar cere 895 Q în acea planificare.

## Control și compunere

- **Intrare și prefix.** Am comparat sursa de 102.414 serii și cele 664 dirijate cu banda de test. Din convoluția directă cu S am refăcut nivelurile și câturile unitare până la prima oprire sau lacună. [Porțile prefixului](../../free_width_arch_07/chair/combined.py) au trecut pe 102.209 active și 869 oprite, cu 11.759+11.675=23.434 T și vârf de 889 Q. Zero erori de valoare, control, inversă, auxiliare, fază de probă sau semn în 289.443.024 de perechi HMR–intrare. Generarea lui c₉ rămâne externă.
- **Pachetul.** La cele 13 îmbinări sunt 99.415 treceri 1→0 de la cₘ=[nivel≥m] la cₘ₊₂. În [proiecția J₄](../../free_width_arch_06/chair/recent.py), dacă schimbăm doar bitul și lăsăm p=1/A₀, diagonala devine 1, iar inversa la [ștergere](../../free_width_arch_02/chair/unit.py) devine 1+p. Semnul neachitat p·Tᵢ e nenul pentru cel puțin un i în **99.414** cazuri. La indexul 1079, m=11, p=2251 și p·T=(2586,4021,2808,1328). Acest defect privește compunerea ipotetică. Testele izolate remaschează corect. Folosiți p←p+(cₘ+cₘ₊₂)/A₀ înainte de a elibera cₘ și simetric la retur. [mask3.flip](../../free_width_arch_04/chair/mask3.py) cere ambii biți simultan.
- **Porturile.** Pentru m=9,17,25 coincid toate A,B,T,D,Q active cu cititorul comun. Din 102.104, 101.880 și 88.732 de intrări active, 29, 27 și 28 au gcd(A,√A′)≠1 în X. [recent.prepare](../../free_width_arch_06/chair/recent.py) înlocuiește extern R cu B la test. [transfer](../../free_width_arch_06/chair/path35.py) reface conversia din A,B și reziduul păstrat cu temporare clasice. O copie suplimentară a lui B ar cere 12m biți, peste cei 24 disponibili.

## Traseu, ieșire și fază

- Am folosit 1.272 de probe ponderate, inclusiv toate cele 731 cu salt, 14 istorice, 664 dirijate și cei doi martori. **25.376 de îmbinări pe sens**, inclusiv 7.558 cu m<k, grade finale 0…35 și salturi de toate lungimile. Ultima pereche nenulă din forma veche ar fi indicat un grad greșit de 2.134 ori pe cele 1.950 de probe din bandă la praguri intermediare. Cu rotația, returul pornit numai din D,K a recuperat exact fiecare stare, controlul și intrarea inversei prefixului. Numai referința a citit S vechi la îmbinări.
- Pentru D=FA și K=F·[(D′B)⁻¹ mod A], cu K=0 la gradul 0, am verificat 7.993.440 de evaluări, refacerea celor 70 de momente și 1.286 de comparații cu perechile native #76. Înlocuirea lui D′ cu A′ păstrând F exterior ar greși la 52.446 din 55.609 rădăcini.
- Am verificat transpunerea măștii pentru K₇₆=UP²K pe cele 579.744 de perechi punct–biți și 259 de relații pentru puterile 0…105. Pentru βₓ=x(G(x)+rₓ), grad G<69 și r nul pe punctele omise, am comparat Σ Tr(βₓ eₓ) cu Tr(Σ GⱼSⱼ)+Σ Tr(rₓK(x)) la rădăcinile scanate. Zero erori pe patru măști. Cele două suporturi sunt în GF(64)*, între punctele omise. Pentru Tr(16·w) la x=196, scanarea dă 0 și 0, iar corecția din momente dă 1 și 0.

[Cod](check.py) · [Rezultate](receipt.json) · [Predare](handoff.json). Reproducere cu prefixul din [brief](../BRIEF.md) și `python -I -B ..\guard.py check.py`. După prefix lipsesc porțile de rutare, conversie, ieșire și integrare Chien, inclusiv validarea globală HMR, T și Q. Cei 148.858 T rămân un subtotal condiționat. Reperul certificat din brief rămâne #76 la 306,231705418 B.
