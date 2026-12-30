# Citirea fazei pe 16 grupe și alternativele de selecție

**VERIFIED, domeniu.** [Neon](../neon_order/REPORT.md) a propus gruparea pozițiilor în funcție de primii patru biți și a testat mai multe formate pe 256 de probe ponderate și 44 de cazuri dirijate. Am adaptat varianta cu 16 grupe la [calculul cu produse simultane](FUSION.md) și am verificat-o pe cele 102.400 de probe din distribuția wₖ² și cele 40 de cazuri dirijate ale rundei. Acestea sunt probe locale. [Registrul integrat](../receipts/fusion_group16.json) include prețul adaptării lui E₃. Nu include prețul selectoarelor E₄…E₃₅ și al inverselor acestora.

## 1. Prețul integrării

| Modul, ambele sensuri unde este cazul | VERIFIED, 32 de grupe | VERIFIED, 16 grupe | Diferența în T |
|---|---:|---:|---:|
| Actualizările de momente | 80.424 | 80.280 | −144 |
| E₁ și E₂ | 2.458 | 2.458 | 0 |
| E₃ | 8.490 | 8.682 | +192 |
| Împachetare și despachetare | 4.004 | 1.722 | −2.282 |
| Fază | 20.125 | 19.215 | −910 |
| **Subtotal cunoscut** | **115.501** | **112.357** | **−3.144** |

În ambele cazuri vârful componentelor cunoscute este de 876 de qubiți. Pentru comparație, raportul agentului a pornit de la 5.288 T pentru împachetare și 20.125 T pentru fază. Acel preț al împachetării fusese deja coborât la 4.004 T. Separăm și propunerea care ar primi direct grupe comprimate de la un selector. Pentru ea nu avem implementare.

## 2. Pozițiile se împachetează din cinci începând

Pentru o poziție xᵢ în baza de puteri păstrăm cei opt biți inferiori. Scriem H[i+hᵢ]=1 unde hᵢ este grupul dat de cei patru biți superiori. Vectorul de markeri are 50 de biți. Sunt necesare doar grupe nedescrescătoare. În interiorul fiecărei grupe ordinea nu contează pentru evaluarea fazei. Perechile (0,0) sunt plasate inițial în stânga. Selectoarele din registrul principal rămân cele în ordine numerică.

După i perechi costul stării este 840−4i+(15+i)=855−3i. De la i=5, starea încape în 840 de fire și păstrăm cele trei cuvinte de lucru de la început. Împachetăm atunci primele cinci perechi, adăugăm câte un marker până la 32, apoi ultimele trei după schimburile mici. Inversăm această ordine la retur. La r=26 și r=25 apar alegeri mai ieftine în lista de planuri de actualizare. Scad cu 51 și 21 T pe sens, respectiv.

[Împachetarea](pack16.py) păstrează o singură dată toate cele 14 produse necesare pentru poziția ultimului marker din fereastră, folosind spațiul care este efectiv liber în această etapă. Indicele este XOR-ul diferențelor indicatorilor de sufix gol, ponderate cu pozițiile lor. Pentru primul marker este suficientă o transformare liniară. Inserarea fiecărei poziții costă 11 produse. În total avem 35×11+34×14=861 T pe sens, cu un vârf de 867.

## 3. De ce E₃ a trebuit schimbat

Înaintea ultimelor trei schimburi sunt ocupate 32×20+47=687 de fire pentru perechi și 72 pentru momente, în total 759. Varianta cubică anterioară ocupa 132 de temporare și ar fi atins 891 de qubiți. [Noua variantă](narrow_cubic.py) ocupă 114 temporare, deci atinge 873. Am păstrat [formula algebrică](DERIVATION.md) și am modificat planificarea în patru locuri.

- Eliberăm un minor înainte de normalizare și îl refacem după aceea. La ștergerea locatorului producem doar minorii necesari la pasul curent.
- În rezolvarea cubică, Z⁴⁵⁵=(Z⁷)⁶⁵ este o normă pe șase biți. Cum Z este un cub, rezultatul se află de fapt în GF(4). Baza (1,70) permite citirea coordonatelor prin biții 0 și 6 în baza polinomială. Factorul afin al rădăcinii cubice se aplică prin două familii de câte 12 produse.
- Folosim temporar cuvântul de amplitudine atunci când este demonstrat zero. După obținerea lui t, ștergem Z prin Z=t³ și îl refacem când e necesar.
- La calculul amplitudinii, folosim o schimbare liniară în loc și refacem un produs înainte de plata măsurătorilor.

[Verificarea izolată](../receipts/e3_group16.json) dă 4.341 T și 1.072 HMR pe sens. Cele 110.628 de cazuri au exact aceleași amprente pentru intrări și ieșiri ca [varianta precedentă](../receipts/e3.json). Sunt incluse 8.188 de probe dirijate suplimentare. Nu s-au observat erori de valoare, restaurare sau fază HMR.

## 4. Faza în 876 de qubiți

La intrare avem 35×20+50=750 de qubiți. Cei 50 de markeri au greutatea fixă 35, deci paritatea lor este unu. Putem aduce H[49] la zero cu 49 de CX și un X. Nicio avansare a indicatorului nu citește un indice mai mare de 34+14=48. La sfârșit indicatorul grupei 15 coincide cu H[49], deoarece ultimul marker are indicele 34+h₃₄. Îl restituim printr-o permutare fixă. Celelalte 15 indicatoare își plătesc măsurătorile prin markerii rămași.

Pentru fază folosim șapte biți inferiori și cinci superiori. Al cincilea bit superior se află deja în cuvântul păstrat. Vârful este 749+4+120+2+1=876. În loc să împrumutăm un bit cu o valoare necunoscută pentru singurul produs de grad cinci, amânăm corecția produsului de grad trei până când refacem părintele. După utilizarea produsului de grad cinci procedăm la fel pentru cel de grad patru. Doi biți clasici sunt suficienți simultan, iar fiecare coeficient este verificat înainte de refolosire. Nu ramificăm calculul în funcție de datele cuantice.

Pe fiecare poziție avem 15 CSWAP, 120 de produse inferioare, 372 de produse cu biții valorii, 26 de monomuri superioare, cinci produse refăcute și 11 pentru reconstrucția indicatorului. Rezultă 549×35=19.215 T. [Simulatorul](phase16.py) verifică măștile originale și transformate, inclusiv refacerea celor 4.095 de măști independente la fiecare probă. [Rezultatul](../receipts/phase16.json) include 18.705 HMR pe probă, dintre care 70 au plata amânată. Au fost testate și 40 de permutări în interiorul grupelor, pe aceleași cazuri dirijate. Nu le adunăm la numărul de intrări distincte.

## 5. O ordine alternativă fără rețea de sortare

Pentru r≥4 luăm D cea mai mare putere a lui doi care nu depășește r. Regula propusă de Neon extrage poziția de rang D de la dreapta. Dacă există mai puțin de D poziții reale, extrage o pereche nulă. Interpretând situația ca o listă deja ordonată cu umplere în stânga, poziția aleasă este mereu r−D în indexare de la zero. După eliminarea ei, lista rămasă respectă aceeași convenție.

Prin urmare ordinea sloturilor este o permutare fixă, independentă de intrare. Pentru E₃…E₁ păstrăm definiția implementată. Obținem blocurile

    3…0, 19…4, 27…20, 31…28, 32, 33, 34.

Primele patru intervale se citesc descrescător. Adresarea statică readuce rezultatele în ordine la frontierele 20, 28 și 32, fără porți de sortare. Înainte de E₃ rămân aceleași șase momente și același prefix împachetat. [Testul](dyadic.py) a verificat toate cele 36 de greutăți, apoi lotul ponderat și cele 40 de cazuri dirijate. [Rezultat](../receipts/dyadic.json). Ambele variante folosesc perechile din datele de referință când lipsește selectorul, deci această permutare nu găsește singură vreun punct din momente.

**VERIFIED pentru această planificare.** Împachetarea mai târzie reduce spațiul de lucru la unele niveluri. Subtotalul devine 113.989 T, cu 1.632 T mai mult decât varianta principală. **PROJECTED.** Pentru același vârf global, selectorul alternativ devine preferabil numai dacă își reduce costul total cu peste 1.632 T față de selectorul numeric. Nu este o limită asupra oricărei planificări posibile.

Pentru martorii pe un suport fix de 35 de puncte cu amplitudini variabile, regula diadică înlocuiește produsul a 35 de indicatori de prezență cu o combinație de produse de 32 de indicatori. Pe aceste restricții gradul observabil al poziției poate scădea de la 420 la 384. Aceasta nu demonstrează un circuit mai ieftin și nici existența unei extensii de grad 384 pe tot spațiul sindroamelor. De asemenea, gruparea relaxează ordinea necesară fazei. Un algoritm complet trebuie să respecte și momentele la fiecare schimb și să refacă toate intrările.
