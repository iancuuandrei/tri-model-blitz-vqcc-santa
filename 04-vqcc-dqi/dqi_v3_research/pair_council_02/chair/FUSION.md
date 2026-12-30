# Actualizarea simultană a mai multor momente

**VERIFIED, pe aceeași interfață.** Păstrăm schimburile E₁…E₃, împachetarea și faza din [arhitectura cu arbore](UPDATE.md). Înlocuim numai calculul Rⱼ ← Rⱼ + gxʲ pentru 0≤j≤2r−3. Prețurile de mai jos presupun că perechea (x,g) este disponibilă. Niciuna dintre aceste actualizări nu o extrage din sindrom.

| Actualizare | T pe sens | T dus și retur | Subtotal cunoscut, T |
|---|---:|---:|---:|
| [Arbore binar și bază patru](../receipts/chain_space.json) | 49.350 | 98.700 | 133.777 |
| [Gruparea Neon, trei temporare de câte 12 biți](../receipts/fusion_neon.json) | 41.637 | 83.274 | 118.351 |
| [Grupare cu împachetare progresivă](../receipts/fusion_early.json) | **40.212** | **80.424** | **115.501** |

Vârful componentelor cunoscute este 876 de qubiți în fiecare rând. Diferența dintre primul și ultimul este de 18.276 T, compusă din 15.426 T pentru gruparea propusă de Neon și încă 2.850 T pentru alegerea planurilor și împachetarea progresivă. Raportul [Neon](../neon_fusion/REPORT.md) a folosit drept referință trecerile de 194.208 T, înlocuite deja în această rundă. Diferența de 110.934 T calculată acolo nu se mai scade din 133.777 T.

## 1. De unde vine economia

Pentru fiecare părinte v=gxˢ, putem produce împreună mai multe valori v·m^(2ᵇ), unde m este x sau x³. Fixăm subcorpul K de ordin 2ᵈ, pentru d divizor al lui 12, și scriem v și m^(2ᵇ⁰) într-o bază a lui F peste K. Pentru indicii b=b₀+jd, coordonatele din K rămân neschimbate sub ridicarea la puterea 2^(jd). În dezvoltarea fiecărui produs apar deci aceleași produse de coordonate, cu alți coeficienți liniari la ieșire.

Un singur CCX poate alimenta toate destinațiile binare cerute prin conjugarea cu CX. Pentru fiecare grup de ținte disjuncte alegem un bit pivot. Înainte de CCX adunăm pivotul în ceilalți biți. Repetăm după CCX. Efectul asupra fiecărei destinații este XOR cu produsul, indiferent de valoarea inițială. Includem astfel și registrele curate pentru copiii interni. Acestea se șterg prin HMR și CZ condiționate de rezultat când ambii factori sunt încă vii. Contorizăm construcții explicite, fără a revendica minimalitatea rangurilor.

**VERIFIED.** [Programul de planificare](plan_fusion.py) citește [sursa Neon](../neon_fusion/check.py) fără a o modifica. A reprodus costurile simbolice de 41.637 T și 39.783 T pe sens cu trei, respectiv patru temporare. A doua variantă folosită peste tot poate urca la 888 de qubiți. Nu o declarăm validată pe 102.400 de probe. Folosim în schimb, pe fiecare nivel, numai configurații care încap în spațiul real disponibil.

## 2. Când se eliberează firele

După i perechi, codificarea Elias–Fano necesită i+31 de markeri pentru 5i biți superiori. Pentru i≥8 consumul de bază este 871−4i. Alegem să împachetăm primele opt perechi împreună. Adăugăm câte o pereche până la i=32, iar ultimele trei se împachetează după E₁. La retur ordinea este inversată. Până la prima împachetare păstrăm tabloul de 840 de fire.

- După opt perechi rămân 839 de fire ocupate. Pentru actualizarea de la r=27 folosim încă 36.
- După 11 perechi folosim 827+48=875 de fire la r=24.
- După 15 perechi folosim 811+60=871 de fire la r=20.
- Înainte de E₃ rămân 743 de fire ocupate. Schimbul cubic atinge 875, iar intrarea în fază are 731 de fire, ca în planificarea precedentă.

Aceste valori presupun că schimburile lipsă nu lasă informație suplimentară la interfață. Orice stare păstrată pentru amortizarea selecției trebuie inclusă în același calcul. Plafonul pe nivel din [registrul detaliat](../receipts/fusion_early.json) este dat de câmpurile start_Q, work_Q și peak. Parametrul cap al căutării nu reprezintă un vârf măsurat.

**PROJECTED, separarea efectelor pe grafurile generate.** Cu toate planurile disponibile, dar păstrând permanent numai 36 de fire temporare, minimul selectabil din acea listă este 41.013 T pe sens. După împachetarea progresivă obținem 40.212 T pe sens. Cuplarea celor două schimbări justifică încă 2.850 T față de varianta inițială Neon. Nu atribuim toată diferența eliberării de qubiți. Doar primul și ultimul rând al comparației dintre cele două metode Galois au fost rulate pe lotul comun.

## 3. Ce s-a verificat independent

[Reexecutarea](fused.py) verifică simbolic la fiecare nivel că toți exponenții sunt atinși o singură dată, inclusiv relația dintre fiecare temporar și factorii utilizați pentru plată. Pentru fiecare dintre cele 88 de configurații ale destinațiilor din varianta progresivă am simulat CX și CCX fără combinare, pe toate cele 144 de perechi de vectori ai bazei și pe 4.096 de cazuri cu destinații inițiale arbitrare. Rezultatul este comparat cu dezvoltarea polinomială în baza binară de referință.

Pe cele 102.400 de probe ponderate și 40 de cazuri dirijate ale rundei am aplicat grupurile de porți folosind combinarea liniară a CX. Am verificat fiecare semn HMR prin produsele pe biți ale factorilor vii. Pe un sens au rezultat 533 de grupuri pentru cei 1.156 de exponenți nenuli, cu 4.080 de măsurători la actualizări. În [lanțul integrat](chain.py) am comparat momentele la fiecare frontieră, markerii, datele fazei și sindromul restaurat. Am păstrat testarea separată a fazei pe aceleași date. Pentru ambele planificări, 32 de perechi la dus și 32 de sufixe la retur provin din datele de referință.

## 4. Două precizări despre propunerile Newton

**VERIFIED.** [Testul de limite](limits_fusion.py) și [certificatul său](../receipts/fusion_limits.json) disting o obstrucție pentru Newton de o afirmație despre toate schimbările liniare posibile.

- Contraexemplul Newton este valabil. Pe suporturile (1,3) și (2,3), cu masca transformată nenulă doar la 1 și valoarea unu acolo, coeficientul necesar la poziția 3 este 2⁻¹=2089 în primul caz și zero în al doilea. O funcție care vede doar aceeași poziție și aceeași tabelă de măști nu poate da ambele rezultate.
- Afirmația că orice schimbare admisibilă trebuie să fie strict diagonală pe blocuri este prea puternică pentru poziții ordonate. Dacă primul dintre cele 35 de sloturi este 4061, toate celelalte sunt forțate. Notăm cu I indicatorul acestei situații. Atunci c₁=g₁+I·g₀, c₀=g₀ și cᵢ=gᵢ pentru i≥2 permit o mască locală la slotul zero prin adăugarea lui I·M(4062). Identitatea a fost verificată pe cele 1.152 de ecuații ale bazei pentru cele două valori ale indicatorului. Aceasta restrânge demonstrația generală, fără să rezolve cazul Newton.
- Pentru B momente Newton și 35−B puncte rămase distincte, rangul este min(B,35−B). Polinoamele Newton sunt monice de grade consecutive, iar restricția la un minor pătrat de dimensiunea minimă este o schimbare triunghiulară de bază a unei matrice Vandermonde nesingulare. La B=18, rangul poate fi doar 17. Am verificat 102 matrici. Exemplele B=2,4,7 din raport rămân corecte.
