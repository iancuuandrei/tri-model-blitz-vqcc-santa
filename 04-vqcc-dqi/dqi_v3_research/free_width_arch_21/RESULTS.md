<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Trei interfețe ale circuitului #76

**VERIFIED, domenii locale.** Am rerulat independent două experimente Astra Max și unul Neon Extra. Toate cele șase fișiere JSON de rezultate și predare coincid octet cu octet. În aceste experimente, nicio variantă nu reduce cu cel puțin 500 T costul circuitului la 889 Q. Aceste măsurători nu se adună cu rezultatele [R20](../free_width_arch_20/RESULTS.md), care are altă intrare.

[Rezultate](RESULTS.json) · [Consiliu](COUNCIL.json) · [Verificarea sumelor](chair/consolidate.py) · [Reproducere](replay.ps1) · [Manifest](RESEARCH.sha256)

## Extragerea și actualizarea derivatelor

**VERIFIED.** [Neon Extra](neon_stream/REPORT.md) a verificat pe 102.400 de probe ponderate, 14 istorice și 256 de margine cinci variante de calcul la granițele referinței. Fiecare are zero diferențe pentru valori, faze, retur și curățare. Pentru cinci semipași, varianta de 888 Q costă 8.820 T dus și întors, față de 6.236 T pentru aceeași sarcină din #76. Comprimarea printr-un singur pol duce la 7.350 T la 936 Q. Creșterea gradului și regenerarea valorilor intermediare consumă câștigul urmărit.

## Primele operații S3 înainte de încheierea sintezei

**VERIFIED.** [Astra Max](max_interlock/REPORT.md) a intercalat 15 evaluări între ultimele două actualizări ale sintezei. Costul este 11.151 T față de 11.079 T, ambele la 889 Q. Pe 102.926 de intrări au trecut 4.940.448 de verificări ale coeficienților de fază. Serviciile păstrate sunt verificate prin relații pe cuvinte. În familia scalară examinată, chiar o înlocuire care atinge limita inferioară a produselor ar economisi cel mult 1.464 T. Rămâne deschisă sinteza simultană la nivel de bit.

## Între deflație și evaluarea tuturor punctelor

**VERIFIED.** [Astra Max](max_sweeps/REPORT.md) a testat omiterea fiecăreia dintre 185 de scrieri. În modelul precis al raportului, fiecare omisiune face imposibilă citirea afină a locatorului. Sunt 72 de produse raționale în C și 63 în E pe fiecare sens. La 42 T pe produs, cele două treceri costă 11.340 T. Din 103.078 de cazuri de intrare, 584 de cazuri dirijate au singularități moștenite. Pentru ele rezultatul este local la interfața testată. Cele 2.267.716 verificări de semne HMR au trecut.

**PROJECTED.** Pentru o scădere de 5.376 T, noua operație ar avea cel mult 5.964 T pentru ambele sensuri. Alternativa care păstrează γ economisește 99 T local și pierde 259 de închideri la scanarea simplă cu toate măștile active. Niciun scor global nou nu a fost stabilit.

**CERTIFIED, exclusiv [#76](../../dqi_astra76_grandfusion_q889/RESULTS.md).** 306,231705418 B pe 307.200 de probe oficiale, 889 Q, 325.266,923695 T taxate pe probă și zero erori observate. Nu s-au construit fișiere de concurs și nu s-a încărcat nimic.

În PowerShell, din acest director, `./replay.ps1 -CheckOnly` controlează manifestul și compară sumele. `./replay.ps1 -Full` adaugă reproducerea tuturor experimentelor sub limitele CPU și de memorie.
