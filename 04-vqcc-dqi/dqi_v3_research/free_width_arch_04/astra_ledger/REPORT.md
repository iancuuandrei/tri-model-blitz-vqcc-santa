<!-- SPDX-License-Identifier: Apache-2.0 -->
# Reciprocă transmisă între cele 17 rânduri

**Verdict — PROJECTED.** Pe traseul ordinar cu același control, suma de **90.822 T** se închide fără dublarea inverselor. Marja de **38,054 T** privește numai plafonul global. Pentru reducerea strict mai mare de 32 de produse echivalente pe sens, suplimentul admis este **strict sub 12 T** dus–întors, deoarece (90 − 32) × 84 − 4.860 = 12. Economia include și alte rânduri din arbore.

## Registru independent — PROJECTED

În convenția din [check.py](../astra_pivot/check.py), la dus sunt 16 pregătiri mascate pe rândurile 18…33 și 16 eliberări pe 19…34. La retur rolurile se schimbă. Cele 16 perechi de câte 72 + 42 T sunt deja incluse mai jos. Pivotul nemascat de la 34 este separat.

| Rânduri | Dus T | Retur T |
|---|---:|---:|
| 18…20 | 6.696 | 6.720 |
| 26 | 1.962 | 1.974 |
| 28…30 | 8.364 | 8.400 |
| 21…25, 27, 31…33 | 13.614 | 13.614 |
| 34 | 1.764 | 1.764 |
| **Total rânduri** | **32.400** | **32.472** |

Pe sens, cele nouă tarife lungi însumează 15.286 − 1.659 − 2.076 − 696 − 467 − 563 + 9 × 12 = 9.933 T. Cu normalizarea de 3.042 T rezultă 45.375 + 45.447 T. Cei 72 T în plus la retur provin din șase schimburi pentru numărător.

**Lățime.** Dacă inversa este rezervată integral și c este constant pe domeniul ordinar, rămân 889 − 12 − 1 = 876 fire variabile. Dacă se păstrează rangurile presupuse pentru acces separat pe acest domeniu, trecerea de la 877 la 876 adaugă 9 × 2 = 18 T. Rămân 20,054 T până la plafon, dar se pierde pragul strict de 32. Această corecție depinde de rangurile pe domeniul restrâns.

## Schimbarea controlului — VERIFIED (identități)

Fie x același coeficient pe ambele porturi, în GF(4096), cu inversa extinsă prin 0⁻¹ = 0. Pachetul v = c x⁻¹ trebuie să devină v′ = v + (c ⊕ c′) x⁻¹. Pentru x ≠ 0, trecerea intactă este corectă exact când c = c′. De pildă, la 1 → 0 următorul produs L = v a poate fi nenul pe ramura inactivă. Plata HMR cu noul control ar lăsa semnul rezidual (−1)^⟨m,v+v′⟩ pentru rezultatul m al măsurării.

**Tranziție — PROJECTED.** Măsurăm v, formăm o singură dată n = N(x), r = n⁻¹ și w = c r. Plătim faza veche prin v = x⁶⁴ w înainte de a modifica w. Facem w ← w + (c ⊕ c′)r, curățăm r și n, apoi producem v′ = x⁶⁴ w. Identitatea N(v′) = w permite curățarea finală. Costul este 15 + 21 + 6 + 6 + 30 = **78 T pe sens** cu ambele controale furnizate. Între rânduri ajung 852 + 2 + 24 = 878 Q. Al doilea control trebuie eliberat înainte de vârful rândului următor. O singură astfel de graniță adaugă **156 T** dus–întors, peste ambele marje. Acesta este costul construcției, fără formarea controalelor, nu o limită inferioară.