<!-- SPDX-License-Identifier: Apache-2.0 -->
# S3 · O celulă Hermite calculată înainte de restaurarea părintelui

**VERIFIED, domeniu local.** Operațiile noi au fost executate la nivel de bit la interfața celor două niveluri din #76. **PROJECTED, 93 T statice** diferență între subansambluri. Economia taxată și vârful întregului circuit rămân necunoscute. Fără credit la pragul de 500 T.

## Intrările și ordinea de execuție

[fixtures76.py](fixtures76.py) verifică sursa și reconstruiește aceleași poziții și valori pe care le folosește primul consiliu, cu sămânța 0x76D310. Setul are 102.400 de probe locale ponderate wₖ² și cele 14 cazuri distincte din audit/controls și audit/extra ale arhivei. Aceste 14 cazuri nu constituie replay-ul istoric de 4.352 de probe. [native76.py](native76.py) folosește formulele de carry și F10 din [astra_return](../astra_return/check.py), reface separat cei 33 de pași și verifică toate capetele. Perechile (D,N) inițiale sunt proporționale pe toate intrările, cu scară diferită pe 102.396. Ambele teste ale fuziunii folosesc scara din F10. Pe cele 18 schimbări de carry refacerea funcționează, iar ramura de escrow nenul nu apare. Intrările sunt reconstruite la nivel de cuvânt.

În [fwalk_unified](../../source76/polarized_gf16_kernels.py#L1163), după întoarcerea copilului de grad 15 și refacerea coeficienților locali din pasul i=1, părintele i=0 este încă deschis. Sunt simultan disponibile r₁, r₀, q₀, cele două capete h₀, γ și H. Fereastra se închide la source_to_payloads. Controalele r₀, q₀ și γ sunt folosite exclusiv în această fereastră. Nu cerem ca A și B de la rădăcină să fie refăcute atunci. La intercalația de mai jos, h₀ nu a fost încă înmulțit cu constanta tail_scalar.

## Identitatea

În F de ordin 4096 scriem mᵢ=X²+X+dᵢ, θᵢ=X+√dᵢ modulo mᵢ, Δ=d₀+d₁. Cele două recurențe pentru locator sunt A=m₀C+r₀B și B=m₀E+q₀C. Notăm cu V=B+γA partea pară inițială și cu η₀,η₁ cele două sarcini la m₁. Folosim r₁=C/E modulo m₁. Indicii de pe η desemnează rânduri, cei de pe d locuri.

La intrarea în intervenție, Z=Eη este chiar cuvântul din h₁. În loc să împărțim cu E pentru a obține η înainte de celula finală, facem pe rând

    T = r₁ Z               = Cη             mod m₁
    S = Δ Z + q₀ T         = Bη             mod m₁
    T′ = Δ T + r₀ S        = Aη             mod m₁
    S ← S + (γ + θ₁) T′

Intrarea pară se combină mai întâi cu θ₁ ori cea impară. Procesăm imparul primul. La pasul par, adunăm T′ la ieșirea impară, apoi dezasamblăm combinația inițială. Rezultatul este (Vη₀+XAη₁, Vη₁+Aη₀). Contribuția în H este partea în X a lui Aη₁ înmulțită cu inversa lui ∏ⱼ≠₁(d₁+dⱼ). Se obține din temporarul deja viu.

Rămâne contribuția lui Cη din locul 1 la interpolarea părintelui. În locul 0, q₀ trebuie înmulțit cu reprezentantul de grad sub doi al lui T **modulo m₀**. În calculul lui S același produs este necesar **modulo m₁**. Produsele brute sunt distribuite simultan către ambele destinații. Când procesăm imparul mai există în rândul par contribuția combinării cu θ₁. Calculăm întâi θ₁T în algebra locului 1 și abia apoi înmulțim cu q₀ în algebra locului 0. [bridge1.py](bridge1.py) verifică cele două aplicații biliniare pe toate perechile de biți din bază. Preînmulțirea lui h₀ folosește λ₁/R₀ și lasă intactă scalarea ulterioară cu R₀.

Pentru locurile 2…7, păstrăm **ponderile originale** λⱼ ale interpolării peste toate cele șapte locuri. Cele 12 forme de date și încă o formă redundantă realizează cele două coeficiente ale contracției cu 13 produse scalare. Schimbarea de coordonate pentru C are rang 16, inclusiv cele patru cuvinte înalte neatinse, iar cea de pe date are rang 12. În testul fizic fiecare formă este calculată pe un pivot și anulată înainte de următorul produs, fără un registru pentru forme. Locul 1 este deja o ieșire Hermite și rămâne neatins.

## Registrul de porți

| Subansamblu la dus | #76, VERIFIED static | Intervenție locală, VERIFIED static |
|---|---:|---:|
| Revenire sursă i=1 | 571 | 99 |
| Celulă Hermite i=1, după reducerea jet | 297 | 844 |
| Interpolare i=0, două rânduri | 1.458 | 1.290 |
| Total | 2.326 | 2.233 |

- 844 = 4×99 + 154 + 126 + 4×42. Pentru rândul impar folosim toate cele patru produse de bază cu ieșiri comune. Pentru rândul par, cele două reduceri diferă doar prin constanta produsului de sus. Ajung trei produse scalare.
- 1.290 = 2×(13×42+99). Toate operațiile liniare și toate CZ condiționate de biți clasici sunt contabilizate separat în [recipisă](../receipts/lowered.json). Sunt 362.388 CX în versiunea simplă, deci aceasta nu este încă o propunere optimizată pentru mărimea descrierii.
- Returul folosește contractul existent [restore_divide_fused0](../../source76/fused_cell.py) și pentru i=1. Acesta și restore_divide au 557 T statice la acea poziție. [sequential](../../source76/r2_early.py#L121) și top_trace rămân la 726+84. Interpolarea originală pe retur rămâne completă. Nu dublăm diferența de la dus.

## Faze și limite

[lowered.py](lowered.py) și [verify_lowered.py](verify_lowered.py) folosesc 852 biți de date, 13 exteriori și un singur registru de 24 reutilizat. Acestea sunt etichete de fire pentru testul izolat. Pozițiile fizice absolute după compilarea întregului circuit nu sunt cunoscute.

1. Cele două T′ trec în baza nativă 2048 înainte de HMR. După inversa secvențială, perechea refăcută este (η₀+θ₁η₁,η₁). Fiecare dintre cele 48 de semne se plătește cu A ori componenta corespunzătoare, chiar în baza așteptată de reverse_pair_fused0.
2. Cele 48 de semne ale celor două interpolări scurte se plătesc imediat pe operanzii refăcuți, cu CZ condiționate. Aceste două familii dau 96 de coeficienți de fază pe intrare.
3. Am executat și prefixul sursei cu 24 de semne, plus cele două prefixe ale returului cu 48. Plata celor trei se verifică prin identitatea cuvintelor la interfața vechilor operații. Recuperarea lui r₁ și a celor două η este explicită. Pentru verificarea locală, 2.431 CCX înseamnă 2.233 la dus și 198 din returul deja bugetat. Nu este costul întregului retur.
4. Cele 168 coloane au toate un martor de semn nenul înainte de plată. După plată, niciun coeficient rezidual din 17.205.552. Nu se însumează cu cele 9.831.744 verificări din primul test care sunt incluse în al doilea. Niciun pivot nou la zero. Toate ieșirile de cuvânt au fost comparate cu identitatea D′K=P²N modulo D.

**PROJECTED.** Pentru integrare ar trebui folosite noile măști și la i=1 în final_cells_fused0, sărită celula 1 la dus și păstrate celulele 2…7. [apply_jet.py](../../source76/apply_jet.py) așteaptă șapte poziții pentru 273 T. Cu noua fereastră trebuie să rămână șase pentru 234 T, diferență deja inclusă mai sus. Contoarele, alocarea clasică, fazele interne ale diviziunilor și verificarea după toate reducerile lipsesc. Bugetul inițial de 500 T nu este atins nici în ipoteza optimistă. Repetarea naivă la copilul următor adaugă pe două rânduri încă patru produse de 99 numai pentru propagarea prin încă un părinte, în schimbul a 168 T de interpolare în acel cadru. Nu multiplicăm economia cu numărul de locuri.
