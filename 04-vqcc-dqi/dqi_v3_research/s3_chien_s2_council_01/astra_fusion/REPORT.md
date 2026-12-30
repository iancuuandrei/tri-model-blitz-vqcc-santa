<!-- SPDX-License-Identifier: Apache-2.0 -->
# S3 #76 · Unirea nivelurilor 17 și 15

**Verdict.** Am înlocuit cele 12 proiecții ale corecției J cu **șapte sume aditive din produsele celulelor terminale**. Cele șapte sume intră peste cele șapte cuvinte deja ocupate. Un transfer liniar în centru face inversa valabilă și când r₁ sau 1+r₁q₁ se anulează. Am verificat ambele sensuri pe aceleași date. **Resping implementarea completă cu macrocomenzile actuale.** Ea depășește bugetul optimist cu cel puțin 930 T în modelul de mai jos, înainte de formarea controalelor. Varianta directă pentru împărțirea auxiliară cere 901 Q. Nu acord economie de build.

## 1. Interfața reală și datele păstrate

În [fwalk_unified, liniile 1163–1316](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/source76/polarized_gf16_kernels.py:1163), rădăcina deflatează A=mC+rB, B=mE+qC, Y=mY′+hC. Notăm X=t², b=γ+t, g=1+br, L=B+bA, m=m₀, R=∏ⱼ₌₁⁷ mⱼ, mⱼ=t⁴+t²+δⱼ. Literele polinoamelor sursă sunt ridicate în t prin X=t². Capul h are patru cuvinte, H este scalar. Partea de jos are 28 de cuvinte η și două τ. Sunt exact 35 de cuvinte de date, peste cele 36 ale locatorului și 13 fire de mediu, în total 865 Q.

Păstrez pașii 7..1 ai [centre_outer154](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/source76/polarized_gf16_kernels.py:1379). Când se termină aceștia, cele două cuvinte terminale sunt τ, iar suma jumătăților de sus ale capetelor deja actualizate este σ. În convenția [S3](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/council/chair/S3.md), S′=Eη mod R, T′=T₀+Rτ, T₀=Cη mod R și σ=(S′₂₆,S′₂₇). În locul produselor de la pasul zero, fac τ ← τ + K(σ+hi(h)), unde hi extrage coeficienții 2,3 și K(u,v)=(2048v,u+v). Acest pas folosește doar CNOT. Inversa reface σ **după** întoarcerea celor șapte interpolări ale copilului și anulează transferul înainte de inversarea centrului.

[check.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_chien_s2_council_01/astra_fusion/check.py) execută direct capetele, centrul, interpolările cu Cⱼ, împărțirea cu Bⱼ la fiecare loc și întoarcerea lor. Nu obține η prin alegerea gratuită a lui C sau E. În sens invers recuperează totul din Z și locator, cuvintele inițiale fiind folosite separat pentru comparații. Singura schimbare în calculul copilului este transferul liniar de la centru.

## 2. Cele șapte sume și demonstrația

Scriu [f] pentru restul canonic modulo m. Fie α=Aη mod R, z=Lη mod R. Definim primele două cifre în baza m prin

    α/R = a₀ + m a₁ mod m²,       z/R = z₀ + m z₁ mod m².

Fie Δⱼ=δ₀+δⱼ, λⱼ=1/∏ₖ≠ⱼ(δₖ+δⱼ), produsul incluzând locul 0. Cum mⱼ=m+Δⱼ, descompunerea în fracții simple dă

    a₀ = Σ λⱼ αⱼ,        a₁ = Σ (λⱼ/Δⱼ) αⱼ,      αⱼ=Aⱼηⱼ mod mⱼ.

La fel pentru z. Cifrele z₀ și z₁ se extrag liniar din reziduurile deja produse. Dintre cifrele lui α sunt necesare numai cele **patru** cuvinte a₁, **două** cuvinte p=(a₀,₁,a₀,₂) și **unul** ρ=a₀,₃. Coeficientul a₀,₀ dispare identic.

Definim

    Tγ(u,v)=(u+γv,v),         Bγ(s)=(s,γs)
    e=hi([z₀+b a₀])=hi(z₀)+Tγ(p)+Bγ(ρ)
    W=[g a₁+r(z₁+ρ)],          k₅=1+r₁q₁.

Din A=mC+rB și Bη=z+bα mod R rezultă mT₀=gα+rz+R K₀ cu K₀=[g a₀+r z₀]. Comparând cifrele modulo m² obținem

    [T₀/R]=W+r₁ e.

Într-adevăr, câtul lui g a₀+r z₀ la m este rρ+r₁e. Termenul rρ vine de la b a₀, iar r₁e este câtul produsului dintre r și [z₀+b a₀]. Analog, mS′=z+bα+qT₀+R Λ, cu Λ=[z₀+b a₀+q[T₀/R]]. Termenii de grad 30 și 31 sunt exclusiv în RΛ. Deci

    σ=hi(Λ)=k₅ e+hi([q W]).
    J=gΛ+b K₀=z₀+g([q W]+q r₁e)+m(ρ+b r₁e).

Aceste egalități păstrează polinoamele de grad mic, inclusiv transportul în coeficienții de sus. Pentru V=h+[q W], u=τ+r₁e și H′=H+ρ, ieșirea exactă este

    y=z₀ + g(V+qu) + m(H′+bu),                  Z=z+R y.

Pătratul fiecărui coeficient este cuvântul pentru scanare. Pentru control, scriptul calculează separat J prin împărțirea lungă din S3 și Z prin recurența completă, independent de această formulă.

## 3. Refolosirea celor șapte registre ocupate

Notăm c=[q g], d=[q r] și D=r₁ I+k₅ K. Matricea K are polinom ireductibil X²+X+2048. Cum r₁ și k₅ nu se pot anula simultan, D este inversabilă pentru orice r,q. Pe ramura regulată q este unitate, iar g este unitate din L=gB mod m. Nu se introduce altă condiție pe locator.

**Înainte de celule**, după transferul din centru, fac

    x=[(h+d H)/c],    f=Tγ(D⁻¹(τ+K(σ+hi(h)))+Bγ(H)),    l=H.

**În cele șapte celule** adun direct x ← x+a₁, f ← f+p, l ← l+ρ. Apoi

    V=[c x+d(z₁+l)]
    u=D(Tγ(f)+Bγ(l)+hi(z₀))+K hi(V)
    y=z₀+g(V+qu)+m(l+bu).

În u, termenii cu K se anulează prin ecuația pentru σ. Aceasta explică schimbarea de la centru. Dacă folosim doar r₁ I, se pierd două dimensiuni la r₁=0. Dacă încercăm să determinăm e doar din σ și W, trebuie să împărțim prin k₅. Ambele excepții apar pe distribuția cerută.

**La întoarcere**, pentru t₀=y+z₀, calculăm R₀=[t₀/g] și w=(t₀+gR₀) div m. Din w=l+bu rezultă u₁=w₂, u₀=w₁+γu₁, l=w₀+γu₀. Apoi V=R₀+qu, x=[(V+d(z₁+l))/c] și f=Tγ(D⁻¹(u+K hi(V))+Bγ(l)+hi(z₀)). După inversarea jeturilor și anularea sumelor, h=[cx+d l], iar D(Tγ(f)+Bγ(l))+K hi(h) este τ+Kσ. Ultimul Kσ dispare exact la reîntâlnirea centrului.

**Rangul șapte din vechiul exemplu** privește suprascrierea cu cele 12 momente ale copilului. Aici se adună sume în registrele părintelui și ale lui τ. Nu se inversează nicio hartă de la η la momente. Pe martorul C=E+(X+651)R_X am verificat toate cele 35 de coloane în patru cadre, inclusiv r₁=0 și k₅=0. Rangul ultimei transformări de șapte cuvinte a fost 7 de fiecare dată. În modelul α independent și z fix, șapte proiecții publice sunt și necesare în cazul general. La r₁ nenul, (ρ,e) determină liber cei trei coeficienți de sus prin ρ+b r₁e, iar a₁ determină restul prin unitatea c. Rangul scade la 5 pentru r₁=0 înainte de transferul din centru.

## 4. Modulul concret pentru celulele 1..7

[bank76.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_chien_s2_council_01/astra_fusion/bank76.py) are două funcții izolate, forward și backward. În coordonatele native din [final_cells_fused0](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/source76/polarized_gf16_kernels.py:1318), fie S valoarea locatorului, A derivata lui, U,W perechea copilului. Ieșirile joase sunt SU și SW+AU, iar sumele înalte consumă AU și AW. Înainte de schimbarea publică de bază θⱼ=X+√δⱼ, perechea lui αⱼ este (AU+θⱼ AW, AW).

- **Dus, 396 T**. Temporarul de 24 primește AW. Îl distribuim prin CNOT și îi adăugăm (A+S)(U+W). După schimbul cu W și măsurarea vechiului W, același spațiu fizic primește AU, pe care îl distribuim și îl măsurăm. Plata se face imediat cu A,U încă vii. SU înlocuiește U și se adună la al doilea rezultat.
- **Întors, 726+99 T**. [sequential](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/source76/r2_early.py:121) recuperează U, adaugă AU în al doilea registru și recuperează W. Două distribuiri liniare identice, înainte și după adunare, extrag exact AU. Singurul produs suplimentar este AW cu W refăcut. Se distribuie, se măsoară și se plătește imediat.
- **Semne**. Pentru fiecare dintre cele două noi măsurări, independent pentru fiecare bit clasic mᵢ, semnul mᵢ·produsᵢ se anulează prin faza aceluiași produs pe operanzi nemodificați. Vechile măști W și U primesc W și U după restaurare. Interiorul diviziunilor rămâne cel moștenit. Testul verifică toate cele 132 de coordonate de mască expuse de model, inclusiv cele 48 suplimentare, prin egalitatea operanzilor. Nu certifică semnele interne ale diviziunilor sau ale noilor transformări exterioare.
- **Vârf local**. O singură pereche temporară este vie peste cele 865 fire, deci 889 Q. Cele șapte cuvinte în care adunăm sunt deja ocupate. Există un test al API-ului cu corpul real sequential și aritmetică simulată la nivel de cuvinte, fără generator. Nu s-a executat un circuit complet.

Un produs pe care nu îl putem extrage prin simplă redistribuire din [jet_macros.joint](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/source76/jet_macros.py:34) este AU. În termenii binari deja plătiți pentru AW, (A+S)(U+W), SU, blocurile mixte A×U și S×W au întotdeauna aceeași matrice. Pentru AU singur sunt diferite. Acest argument include și accesul la produsele binare individuale ale multiplicatorilor existenți.

## 5. De ce transpunerea produselor qC deja plătite nu ajunge

Am verificat independent [interpolarea directă](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/source76/stack/fixed_input/runs/20261118T032100Z-dqi-outer-splice/held_phase_splice.py:106). Pentru un rând, aplicația trilineară trimite (q,C,η) în q·Σⱼ λ′ⱼ(Cⱼηⱼ mod mⱼ) mod m. Înmulțirea exterioară se face în alt corp decât înmulțirile interioare. Grupând (q,C) contra (η,ieșire), cele șapte blocuri au rang 4 fiecare, în total 28 peste F. Pentru fiecare j, matricile I, Mⱼ, M₀, M₀Mⱼ sunt independente, cu Mⱼ matricea înmulțirii cu X la δⱼ. Diferența Mⱼ+M₀ are un singur element nenul și δⱼ≠δ₀.

În cele 32 de coordonate qᵢ Cₖ am calculat intersecțiile cu sursele plătite.

| Produse accesibile, pe ambele sensuri | Rang disponibil | Intersecție cu cele 28 | Lipsesc |
|---|---:|---:|---:|
| Cele 15 evaluări din xform | 15 | 12 | 16 |
| Toți coeficienții produsului polinomial qC | 17 | 14 | 14 |
| Cele 15 evaluări și toate cele patru produse de la m | 19 | 15 | 13 |

Modelul permite orice coeficienți care depind de η pentru combinarea acestor produse, cu q și C independente pe domeniul algebric. Chiar și pentru un produs brut de biți dintr-o evaluare, extragerea componentei de grade Frobenius (1,1) dă un multiplu al lui q(p)C(p). Orice formă binară este o urmă Tr(lx). Se aplică argumentul după fixarea lui η. Nu acoperă produse noi care amestecă η înainte de multiplicare, ori relații folosite exclusiv pe o promisiune fizică. Aceasta exclude mutarea gratuită a întregului direct_cross în produsele qC, în oricare dintre sensuri.

## 6. Prețul ambelor sensuri și limita fizică

**VERIFIED pentru pozițiile vechi.** Am recitit din arhivă contorii apelurilor, inclusiv postprocesarea de 273 T. Cele șapte celule actuale costă 7×(297+810)=7.749 T statice. [Bugetul anterior](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/audit/budget.json) acordă suplimentar 2.916 pentru direct_cross, 366+810 pentru celula 0, 476 pentru centru, 268 pentru înlocuirea revenirii și 168 pentru margine. Plafonul optimist este 12.753 T. Este un plafon pentru acest program, cu restul apelurilor neschimbat.

**PROJECTED pentru programul separat.** Am tarifat c și g ca jeturi native, D ca multiplicare în extensie urmată de închiderea cu norma păstrată, iar actualizările scalare cu produse existente. Nu acord preț de circuit măsurat candidatului.

| Operații noi în ambele sensuri | T statice |
|---|---:|
| 7×(396+825) | 8.547 |
| c înainte și după celule, 2×(252+726) | 1.956 |
| D înainte și după celule, 2×(99+338) | 874 |
| Cele patru perechi de actualizări Tγ și Bγ | 336 |
| d H și d(z₁+l) | 168+396 |
| q u pe patru coordonate | 308 |
| Doar restul lui g(V+qu) | 978 |
| b u | 168 |
| **Subtotal** | **13.731** |

După celule mai rămân **3.706 T** pentru restul programului dacă cerem 500 economie. Subtotalul omite formarea controalelor, transferul în grad înalt al produsului cu g, obținerea simultană a locatorului și a cadrelor, precum și orice plată de fază suplimentară la inversările de ordine. Chiar eliminând toate cele 4 T condiționate din fiecare dintre cele 12 închideri modelate, rezultă 13.683 T, cu **930 peste** plafon. Limita privește acest program cu apeluri separate. O nouă descompunere comună a transformărilor poate schimba prețul.

**Două impedimente fizice independente.** Dacă păstrăm r₁ și q₁, stocarea lui k₅ în 12 fire și [împărțirea nativă](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/source76/stack/code/npclose.py:24) cu temporar de 24 ating 865+12+24=901 Q. În plus, înainte de revenirea sursei în fwalk sunt vii r,q, dar nu sunt restaurate toate perechile Aⱼ,Bⱼ necesare jeturilor. La final_cells sunt A,Be și raportul de margine deja readus la coeficient, iar r,q au fost suprascrise. Formulele de mai sus nu presupun că o asemenea coexistență este gratuită într-un build. Testul de preț o acordă deliberat gratuit și tot respinge implementarea. Vârful și costul complet rămân necunoscute.

## 7. Acoperire

- **102.400** de exemple locale ponderate wₖ² cu sămânța 0x76D310 și ordinea #76, 716.800 celule de sufix în fiecare sens. Zero nepotriviri pentru J, Z, recuperarea registrelor și întoarcerea copilului. Omiterea lui J schimbă toate cele 102.400 de rezultate. Câte 28 de cazuri cu r₁=0 și k₅=0.
- **14/14** martori istorici din audit/controls.json și audit/extra.json, inclusiv cele 12 intrări din cele două fișiere ale sursei. Am refăcut D,N cu diagnose63 în ordinea #76, verificat D față de ranks76 și comparat coeficienții pătrați cu packed. Sunt doar martorii individuali.
- **140** de coloane pe martorul de rang șapte în patru cadre, tot cu verificare packed. Exemplul de rang șapte este algebric, fără dovadă că este un sindrom fizic.
- **16.128** perechi de vectori de bază pe API-ul jeturilor, câte 48×48 pentru fiecare loc, zero diferențe la date, cele șapte registre inițial ocupate și măștile expuse. Operanzii din diviziunile interne sunt modelați prin contract.
- Reproducerea se face din acest director cu prefixul impus și `python -I -B ..\guard.py check.py`. [Rezultate](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_chien_s2_council_01/astra_fusion/receipt.json) și [predare](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_chien_s2_council_01/astra_fusion/handoff.json). Fără generator complet, verificator, fișiere de circuit sau calificare nouă.

