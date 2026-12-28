# Druhé kolo optimalizací fLMCP

Při pěti úpravách v Jam se šesti poslechy a sestavením editovatelného
projektu se čekání ve sledovaném scénáři zkrátilo o 1,55 s. Kontrola,
úprava a návrat uloženého projektu se zrychlily o 603 ms. Agent dostal při
stejných 18 voláních o 1 970 textových tokenů méně. Úspěšnost vyhledávání
na nových zadáních zůstala stejná.

## Jak výsledky zopakovat

Výchozím bodem je přesně sloučení PR #44. V kořeni úplného klonu s vývojovým
prostředím a audio závislostmi spusťte v PowerShellu tento blok. Potom stačí
příkaz z příslušného řádku tabulky. [Podmínky měření](second-pass.md#reproduce-the-comparisons)
uvádějí verze knihoven, nastavení volitelného tokenizéru i přípravu projektu.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$base='6439e768733058a52e22dc31956e342161cf8e50'
function Measure-Session { .venv/Scripts/python.exe scripts/measure_workflows.py --base $base --head HEAD @args }
function Test-Session { .venv/Scripts/python.exe scripts/check_session_regressions.py @args }
```

**Živé testy FL spouštějte výhradně v jediné vlastní testovací instanci
s připraveným projektem PassTwoBench.flp.** Použijte `$owned = Get-Process FL64`
jen po ověření, že jde opravdu o tuto instanci. Příkazy `roundtrip` a
`check_session_live.py` do projektu zapisují. Po aktualizaci fLMCP je pro
kontroly uvnitř FL třeba aktualizovat bridge přes `fl_setup(action="update_bridge")`.

### Čekání při práci

Časy jsou v milisekundách jako medián [Q1–Q3]. Každý řádek vyhrál ve všech
7 párech, u řádků s příznakem `--pairs 13` ve všech 13. Časy se překrývají,
proto je nesčítejte. Poslech znamená zhotovení souboru, délka jeho přehrání
ani rozhodování člověka či modelu se do času nezapočítávají.

| Úkol | Před | Po | Změna | Příkaz |
|---|---:|---:|---:|---|
| FLP, čtyři úpravy, náhled, zápis, ověření a návrat | 863 [824–929] | 260 [235–301] | −69,9 % | `Measure-Session edit` |
| Totéž na druhém projektu | 1 337 [1 039–1 548] | 312 [300–365] | −76,7 % | `Measure-Session edit --held` |
| Osm taktů, tři WAV, trap | 3 338 [3 257–3 579] | 2 630 [2 562–2 681] | −21,2 % | `Measure-Session sketch --previous f3090c8` |
| Osm taktů, tři WAV, house | 3 735 [3 626–3 857] | 2 421 [2 390–2 526] | −35,2 % | `Measure-Session sketch --held` |
| MCP v procesu, výpis nástrojů, mix a simulovaná úprava | 325 [302–370] | 187 [167–207] | −42,3 % | `Measure-Session catalog --previous ecfcaea` |
| FL, záloha čtyř insertů s osmi efekty, 10 → 4 výměny s bridge | 354 [353–370] | 169 [168–171] | −52,2 % | `Measure-Session checkpoint --previous 22e7d32` |
| FL, dva inserty, 6 → 3 výměny | 209 [204–214] | 114 [113–116] | −45,1 % | `Measure-Session checkpoint --held --previous 22e7d32` |
| FL, uložení EQ 2, obnova a ověření všech 36 hodnot, 13 → 7 výměn | 531 [492–563] | 325 [288–359] | −38,8 % | `Measure-Session roundtrip --scratch-pid $owned.Id --previous 5ab853e --pairs 13` |
| FL, uložení EQ 2, 8 → 1 výměna | 340 [327–363] | 68 [68–80] | −79,9 % | `Measure-Session patch --previous 5ab853e` |
| FL, uložení Limiteru, 8 → 1 výměna | 327 [322–345] | 66 [63–67] | −79,7 % | `Measure-Session patch --held --previous 5ab853e` |
| FL, první a opakované mapování EQ 2, 8 → 2 výměny | 255 [254–261] | 81 [78–84] | −68,2 % | `Measure-Session map --pairs 13 --previous 22e7d32` |
| FL, první a opakované mapování 3x Osc, 8 → 2 výměny | 278 [275–281] | 123 [117–130] | −55,7 % | `Measure-Session map --held --pairs 13 --previous 22e7d32` |
| Volitelný Jam, pět úprav, šest WAV a projekt, jump up | 5 402 [5 097–5 574] | 3 852 [3 711–4 161] | −28,7 % | `Measure-Session revisions --pairs 13` |
| Volitelný Jam, totéž pro roller | 6 775 [6 297–8 470] | 5 079 [4 970–5 519] | −25,0 % | `Measure-Session revisions --held` |
| Volitelný DnB náhled, jump up | 2 388 [2 219–2 446] | 1 809 [1 750–1 877] | −24,2 % | `Measure-Session preview` |
| Volitelný DnB náhled, roller | 2 390 [2 294–2 696] | 1 992 [1 776–2 292] | −16,7 % | `Measure-Session preview --held` |

Měření střídala pořadí verzí v oddělených procesech na sdíleném počítači.
Předem dané minimum bylo 15 % i 50 ms, oddělená mezikvartilová rozpětí a
alespoň 6/7 nebo 11/13 výher. U každé série je dohledatelná její konkrétní
[verze kódu](second-pass.md#replication-review-and-provenance).
[Surová data](../benchmarks/session-results.json) včetně neúspěšných pokusů
shrne `.venv/Scripts/python.exe scripts/session_report.py`.

### Agent, kontext a správnost

| Metrika | Před | Po | Rozdíl | Příkaz |
|---|---:|---:|---:|---|
| 18 volání, tokeny textu odpovědí | 9 450 | 7 480 | −20,8 % | `Measure-Session trace --pairs 3` |
| 50 skrytých zadání, tokeny | 79 183 | 56 771 | −28,3 % | `Measure-Session requests --held --pairs 3` |
| Stav s 511 notami, bajty odpovědi SDK | 384 523 | 267 866 | −30,3 % | `Measure-Session agent --held --pairs 3` |
| První mapování před poslechem, 114 parametrů, výměny s testovacím bridge | 7 | 1 | −85,7 % | `Test-Session --layout` |
| Odmítnutí chybných parametrů před zápisem | 0/5 | 5/5 | +100 p. b. | `Measure-Session guard --pairs 3` |
| FL, nalezení kanálu jménem po nečinnosti | 0/3 | 3/3 | +100 p. b. | `Measure-Session idle --pairs 3` |
| FL, obnovené parametry 3x Osc | 104/114 | 114/114 | +8,8 p. b. | `Measure-Session roundtrip --held --pairs 3 --previous 5ab853e --scratch-pid $owned.Id` |
| FL 26.2, chybná frekvence vestavěného EQ | 3/120 | 0/120 | −2,5 p. b. | `.venv/Scripts/python.exe scripts/check_session_live.py --scratch-pid $owned.Id --builtin-eq` |

Tokeny počítá o200k_base. Počet volání agenta zůstal 18, přenesená data
v tomto scénáři klesla o 10,5 %. Tři opakování měla shodné počty tokenů
u vyhledávání i přehrané sekvence. Bajty zahrnují obě reprezentace SDK.
Uživatel klienta čtoucího pouze strukturovaná data na tokenech ušetřit
nemusí. Test EQ vyžaduje samostatnou relaci pro každou verzi bridge.
Opakování téhož vstupu neměří četnost chyb u uživatelů.
Ve dvou dalších průchodech s již uloženou mapou klesl počet výměn z pěti
na jednu. Oba způsoby rozpoznávání ovladačů používají stejné živé hodnoty.

Ze 46 jednoznačně hodnotitelných nových požadavků zůstalo správně 9
prvních výsledků a 18 výsledků do třetího místa. Čtyři vyžadovaly zdržet se
akce. [Skutečný agent](blind-results.md) splnil 6 z 10 vybraných cílů,
třikrát potřeboval živé FL a jednou nedostatečně upřesnil, co má smazat.
Všech osm zvolených akcí bylo přijatelných. Proběhly dva dotazy na upřesnění,
jedno přeformulování hledání a žádné opakování akce. Srovnání úspěšnosti
dvou nezávislých agentů na obou verzích z tohoto pokusu neplyne.

### Cílené testy chyb a obnovy

Z celkem 1 000 kontrol prošlo na výchozí verzi 189, po úpravách všech 1 000.
Dvě kontroly souběžných změn se spouštějí v obou prvních řádcích a v součtu
jsou započtené jen jednou.
Tabulka uvádí počet splněných kontrol na stejných vstupech. Rozptyl časů
se tady neměří. [Podrobný postup](second-pass.md#safety-and-recovery)
rozlišuje technické chyby, kontrolní případy s platnými vstupy a neúplné pokrytí v původní verzi.

| Ochrana | Před | Po | Navíc | Příkaz |
|---|---:|---:|---:|---|
| Noty, schválené operace, zálohy, nastavení a obnova | 2/35 | 35/35 | 33 | `Test-Session --followup` |
| Odmítnutí zápisu po přerušeném ukládání a zachování historie | 10/16 | 16/16 | 6 | `Test-Session --tx-history` |
| Rozsah čtení a chybějící jméno pluginu | 1/9 | 9/9 | 8 | `Test-Session --bounds` |
| Nečitelný efekt v mixu | 0/8 | 8/8 | 8 | `Test-Session --slots` |
| Záměna pluginu mezi dávkami zápisů | 0/13 | 13/13 | 13 | `Test-Session --writes` |
| Nedostupné ovladače, přerušené zápisy a soubory | 2/31 | 31/31 | 29 | `Test-Session --recovery` |
| Chyba textového zobrazení po úspěšném zápisu | 0/9 | 9/9 | 9 | `Test-Session --display` |
| Zpětné čtení a návrat po chybě | 9/13 | 13/13 | 4 | `Test-Session --readback` |
| Pravdivý stav rozpracované změny | 0/9 | 9/9 | 9 | `Test-Session --progress` |
| Změna formátování a chybějící přílohy | 4/15 | 15/15 | 11 | `Test-Session --presentation` |
| Maximální krok EQ v dB | 4/16 | 16/16 | 12 | `Test-Session --units` |
| Ověření hodnot po zápisu | 2/12 | 12/12 | 10 | `Test-Session --semantic` |
| Zamčené a ztracené nahrávky | 0/6 | 6/6 | 6 | `Test-Session --capture` |
| Opožděné čtení vestavěného EQ | 0/9 | 9/9 | 9 | `Test-Session --builtin-eq` |
| Hledání hodnoty v reálných jednotkách | 0/22 | 22/22 | 22 | `Test-Session --probes` |
| Ruční posun během poslechu | 2/8 | 8/8 | 6 | `Test-Session --precision` |
| Neplatná normalizovaná hodnota | 2/34 | 34/34 | 32 | `Test-Session --normalized` |
| Změna dosud nepoužitého ovladače a počet čtení | 3/31 | 31/31 | 28 | `Test-Session --layout` |
| Obnova mixu při změně efektu nebo chybě čtení | 13/27 | 27/27 | 14 | `Test-Session --limiter` |
| Ověření hodnoty v Pitcheru a hlášení chyby | 1/28 | 28/28 | 27 | `Test-Session --pitcher` |
| Rozlišení skutečného kroku Pitcheru od sousedních hodnot | 5/20 | 20/20 | 15 | `Test-Session --speed` |
| Přesnost obnovených a prolínaných hodnot pluginů | 0/25 | 25/25 | 25 | `Test-Session --exact` |
| Automatický návrat po poslechu, včetně přerušení a ztraceného zápisu | 0/18 | 18/18 | 18 | `Test-Session --design-rollback` |
| Návrat propojených ovladačů a kontrola ostatních hodnot | 2/10 | 10/10 | 8 | `Test-Session --coupled` |
| Přesný návrat stropu limiteru na Masteru | 3/12 | 12/12 | 9 | `Test-Session --ceiling` |
| Odlišení zamítnutého návrhu od odeslaného zápisu | 2/23 | 23/23 | 21 | `Test-Session --dispatch` |
| Shoda všech parametrů limiteru se zálohou před zápisem | 4/16 | 16/16 | 12 | `Test-Session --master-layout` |
| Odmítnutí před předáním příkazu, potvrzené zrušení a ztracené odpovědi | 4/32 | 32/32 | 28 | `Test-Session --publication` |
| Obnova po přerušené variaci a přesná kontrola celého původního zvuku | 5/21 | 21/21 | 16 | `Test-Session --variation-reset` |
| Odmítnutí přímo ve FL a částečně přijaté dávky | 1/30 | 30/30 | 29 | `Test-Session --callback` |
| Výjimka při čtení ovladačů během obnovy | 1/21 | 21/21 | 20 | `Test-Session --getters` |
| Obnova pluginu s mezerami v číslování parametrů | 4/18 | 18/18 | 14 | `Test-Session --sparse` |
| Neúplný odečet EQ nebo limiteru před úpravou | 4/40 | 40/40 | 36 | `Test-Session --eq-read` |
| Obnova mixu a zvuku, ověření zápisů a čtení bez dávkování | 16/48 | 48/48 | 32 | `Test-Session --adapters` |
| Výpadek nebo změna slotu EQ a limiteru | 8/28 | 28/28 | 20 | `Test-Session --fit-slots` |
| Starší názvy identifikátorů a samostatné čtení počtu parametrů | 9/63 | 63/63 | 54 | `Test-Session --page-formats` |
| Limiter s nesouvislým číslováním kolem hranice 512 parametrů | 3/24 | 24/24 | 21 | `Test-Session --limiter-pages` |
| Ověření výběru efektů při každém kroku ladění | 4/12 | 12/12 | 8 | `Test-Session --iterations` |
| Počet parametrů přímo na stránce, zobrazená hodnota a přesný název efektu | 22/43 | 43/43 | 21 | `Test-Session --adapter-contracts` |
| Odmítnutí nepodporované metody přes protokol 2 a zachování ostatních chyb | 16/36 | 36/36 | 20 | `Test-Session --count-rpc` |
| Obnova pouze odeslaných změn mixu, zachování souběžných úprav | 1/52 | 52/52 | 51 | `Test-Session --mix-scope` |
| Návrat k nejlepšímu zvuku bez přepsání dalších ovladačů | 2/16 | 16/16 | 14 | `Test-Session --best-scope` |
| Odmítnutí vestavěného EQ před zápisem, obnova po částečném zápisu | 4/14 | 14/14 | 10 | `Test-Session --eq-refusal` |
| Obnova faderu a limiteru při chybě čtení vedlejšího efektu | 2/14 | 14/14 | 12 | `Test-Session --unrelated-fx` |
| Odmítnutí neplatné stopy bez přepsání ruční změny | 12/15 | 15/15 | 3 | `Test-Session --track-refusal` |

Na `dbc124b` prošlo 8/14 a 12/15 případů z posledních dvou řádků.
Zpřísnění kontroly efektů v této větvi mohlo po chybě ponechat Master
na −4 dB. Při automatickém návratu se teď čtou jen dotčené ovladače.
Závěrečná kontrola zůstala úplná a hlásí i nedostupný vedlejší efekt.
Když FL odmítne stopu před zápisem, obnova na ni nesáhne. Obě ochrany
vyžadují aktualizovaný bridge.
Na FL 26.2.3 proběhla i kontrola tří odmítnutí stopy 999 a návratu
faderu, limiteru, panoramy, sterea a pásma EQ. Po simulované chybě
čtení hlásil nástroj neúplné ověření. Následné porovnání obou stop
nenašlo rozdíl ani v přesné hodnotě limiteru. Příkaz je
`.venv/Scripts/python.exe scripts/check_session_live.py --scratch-pid $owned.Id --mix`.

Na `8d08fcc` prošly v každé ze skupin `--best-scope` a `--eq-refusal` jen čtyři případy. Po přijetí
lepšího zvuku si optimalizátor dál pamatoval starší zápisy. Při dalším
pokusu s filtrem proto přepsal i ručně změněnou rezonanci. Na 3x Osc
ve FL 26.2.3 nyní po 12 zápisech prvního návrhu a jednom zápisu druhého
návrhu vrátil jen ten druhý. Samostatnou úpravu zachoval a ohlásil.
Test použil řízené hodnocení a skutečné ovladače. Výslovné obnovení
zálohy následně vrátilo všech 114 hodnot.

Obnova mixu dříve mohla jako první sáhnout na EQ i po odmítnutí změny.
Aktualizovaný bridge rozlišuje odmítnutí před zápisem od selhání
v průběhu zápisu. U staršího bridge nemusí být rozdíl rozpoznatelný.

Na `205b68f` prošlo 7 z 52 kontrol. Nezávislá revize ukázala, že po
odmítnutém zásahu do limiteru mohla obnova přepsat ručně změněný Drive
z 0,33 na 0,41. Na `5f09936` si server pamatuje zápisy od každé zálohy.
Vrací jen tyto změny a zbývající rozdíly oznámí. Po ztrátě odpovědi
musí počítat s tím, že zápis proběhl. Souběžnou úpravu téhož ovladače
pak nedokáže rozlišit. Ručně vyvolaná obnova nadále vrací celou zálohu.

Na `ea8c09a` prošlo 24 z 36 nových kontrol. Když starší adaptér
vrátil počet parametrů na stránce a přes protokol 2 odmítl samostatný
dotaz, mapování i změna filtru selhaly. Oprava obnovila 12 dříve
funkčních kombinací. Dalších 20 kontrol ověřuje, že jiné chyby
zastaví plán nebo po zápisu zabrání falešnému potvrzení.

Na `0d75b85` uspělo 17 ze 43 dalších zkoušek. Po opravě fungují
i adaptéry, které uvádějí počet parametrů na stránce a výslovně
nepodporují samostatný dotaz na počet. Výpadek spojení nebo rozpor
mezi oběma počty dál zablokuje ověření. Po zápisu dostane agent
skutečný text hodnoty i z pole `display`. Záloha zachová název efektu
včetně koncových mezer.

Na `2e62a72` odhalila další kontrola tři problémy s kompatibilitou.
Plugin mohl potvrdit změnu, ale při následném čtení se odmítlo označení
`index` místo `idx`. Chyběla podpora samostatného počtu parametrů a čtení
limiteru mohlo selhat od 513. ovladače. Tři původní testy z PR #44 jsou
zpět v původním znění. Starší adaptéry bez položky `total` potřebují
jeden dotaz navíc na stránku. Při živé zkoušce ve FL čtyři varianty
adaptéru obnovily všech 114 hodnot. Při vynechání efektu v prvním čtení
zůstalo sedmé pásmo EQ na +6 dB i při vícekolovém ladění.
Test velkého limiteru zachoval skutečné hodnoty Fruity Limiteru a
doplnil simulované řádky do 513 parametrů. Následná skutečná změna
stropu z 0 na −1 dB a návrat proběhly na původním pluginu.

Verze `231ee69` prošla 21 ze 48 kontrol adaptérů. Čtyři dříve funkční
obnovy mixu a osm samostatných čtení se podařilo znovu zprovoznit.
Část nových testů vyžaduje i dodatečné ověření zápisu, které v původní
verzi chybělo. Při výpadku čtení názvu efektu mohl limiter místo
povoleného kroku 2,5 dB skočit z −9 na −1,31 dB. Jednokroková úprava
teď znovu ověří vybrané sloty při druhém čtení, které už prováděla.
Při čtyřech zkouškách se skrytým slotem na skutečném FL zůstalo
sedmé pásmo na +6 dB. Oba simulované adaptéry změnily frekvenci
ve skutečném EQ 2 a obnovily mix. Při ztrátě odpovědi vrátily
osm parametrů 3x Osc a souhlasilo všech 114 hodnot.

Na `2ec9f5b` prošly jen 2 z 18 kontrol adaptérů. Záloha mohla vynechat
propojený parametr, který po automatické obnově zůstal na 0,75 místo 0,41.
Nyní server nesoulad ohlásí a úplná záloha umožní ruční návrat. Oba typy
adaptéru jsem napodobil překladem čísel u skutečného 3x Osc. Po obnově
souhlasilo 114/114 hodnot v obou případech. Adaptér s mezerami vyžaduje
další čtení. Běžné FL používá souvislá čísla.

U sedmého pásma EQ 2 mohla chyba čtení změnit +6 dB na −2,5 dB při
limitu 2,5 dB. Po opravě zůstala při šesti simulovaných poruchách
hodnota ve FL na +6 dB. Dva úspěšné opakované odečty umožnily změnu na +3,5 dB.
Při běžném úspěšném odečtu žádné volání nepřibylo. Test obou oprav běží
v `.venv/Scripts/python.exe scripts/check_session_live.py --scratch-pid $owned.Id --synth 4`.

Přísná kontrola vyžaduje přesný zápis i výslednou hodnotu. Na původním
`main` se ovladač někdy vrátil správně díky zaokrouhlení nahoru. Meziverze
`2ca3f1a` po zaokrouhlení dolů hlásila úspěch při 76/256 místo 77/256.
Na skutečném 3x Osc s pevně daným vyhodnocením poslechu se po automatickém
návratu 12 ovladačů shodovalo všech 114 hodnot před ruční obnovou.
Server rozpoznal i simulovanou ztrátu zápisu. Ověření stojí jedno čtení
celého pluginu navíc a pohyblivý parametr může přesnou kontrolu odmítnout.

V meziverzi `77b125f` dokázal návrat jednoho parametru změnit sousední
rezonanci z 0,5 na 0,75. Server teď obnoví celou skupinu ovladačů, na které
zapisoval, a porovná všechny hodnoty s nejlepším poslechem. K tomu uchovává
jednu mapu hodnot navíc. U stropu limiteru odhalí i odchylku 2⁻²¹ po zápisu.
Ostatní kontroly mixu mají původní toleranci. Jde o simulace chování pluginů.

V meziverzi `6433d8e` mohl po chybě vstupní kontroly první zápis provést
sám návrat k výchozímu zvuku. Takto dokázal přepsat i ruční úpravu.
První oprava evidovala ovladače při vstupu do funkce odesílající dávku.
Při ztrátě potvrzení se server pokusí obnovit celou odeslanou dávku. Na skutečném 3x Osc
po simulované chybě před zápisem neodeslal žádnou dávku. Po výpadku čtení
vedlejšího ovladače až po zápisu vrátil 12 změn a ověřil všech 114 hodnot.
Když se čtení neobnoví, server úspěch nepotvrdí. Příkaz pro oba případy je
`.venv/Scripts/python.exe scripts/check_session_live.py --scratch-pid $owned.Id --synth 4`.

Revize `b3cc64a` ještě nerozeznala chybu při samotném předání příkazu.
Po neúspěšném zápisu souboru s příkazem mohl návrat přepsat ruční změnu
z 0,33 na 0,25. Nově server vynechá příkaz, který neodeslal nebo u nějž
má potvrzené zrušení. Při simulaci odmítnutí na 3x Osc neodeslal žádnou
změnu. Při skrytí odpovědi po skutečném zápisu vrátil 12 ovladačů.
U variace vrátil osm ovladačů i při nečitelném sousedním parametru.
Po obnově navíc načte celý plugin. Při trvající chybě čtení úspěch
nepotvrdil. Nezávislé načtení po skončení simulace ukázalo ve všech
čtyřech případech přesnou shodu 114 hodnot. Příkaz je stejný jako výše.

Na `1430680` ještě mohlo odmítnutí přímo ve FL spustit zbytečný
zápis. Ten přepsal ruční změnu z 0,33 na 0,25. Nově bridge výslovně
potvrzuje odmítnutí před zápisem. Při obnově čte všechny názvy a pouze
hodnoty, které má vrátit. Výjimka při čtení sousedního ovladače tak
nebrání návratu. Následná úplná kontrola stále vyžaduje všechny hodnoty.
Obě změny vyžadují aktualizaci bridge a nepřidávají další výměnu s FL.

Při testu `--synth 4` dostalo skutečné FL úmyslně zastaralé názvy.
Odmítlo všech 12 návrhů při návrhu zvuku a všech 8 při variacích.
Server neodeslal žádnou vratnou změnu. Při odmítnutí jediného parametru
vrátil přesně zbývajících 11 a 7. Před ručním úklidem se pokaždé
shodovalo všech 114 hodnot. Výjimku uvnitř čtení jsme simulovali offline.

Přejmenování sousedního parametru limiteru na Masteru původně umožnilo
30 zápisů při hledání správného stropu. Po opravě nenastal ani jeden.
U vybraného limiteru musí souhlasit celé rozložení se zálohou. Za hranicí
512 parametrů to vyžaduje jedno další čtení na každých započatých 128.
Na Fruity Limiteru kontrola zastavila změnu po simulovaném přejmenování.

Na závěr v jednorázovém projektu s prázdným Masterem a insertem 5 spusťte
`.venv/Scripts/python.exe scripts/check_session_live.py --scratch-pid $owned.Id --mix`.
Test načte Fruity Limiter a Pitcher a ponechá je v projektu. Při jedné
simulované chybě čtení zůstal skutečný Gain na 0,375 a server rozdíl
ohlásil. Platilo to i po předchozím snížení hlasitosti Masteru o 4 dB,
které server správně vrátil. Při vynuceném
návratu stropu z −1 na 0 dB stačil jediný zápis. Pitcher na FL 26.2.3
zaokrouhlil rychlost dolů po 1/256 ve všech 31 měřeních. První oprava
proto chybně zamítla všech pět předvoleb. Po úpravě prošly všechny a
simulovaný ztracený zápis server rozpoznal. Ověření porovnává skutečnou
hodnotu s požadavkem, kontrola celé vokální sestavy zde neproběhla.
Při prolnutí stejných nastavení i návratu z hodnoty 0,5 zůstaly zachované
oba ověřované kroky Pitcheru, 199/256 a 7/256. Nové snímky uchovávají plnou
přesnost. U starších souborů nejde zpětně dopočítat ztracené číslice.

## Cena změn a další priority

- Menší alokace snížily špičku procesu u prvního FLP z 358,6 na 116,5 MiB.
  Kontrola neuložených změn v tomto měření vracela pevně čistý stav.
  Návrat souboru se ověřil bajt po bajtu. U zvuku se porovnávaly celé WAV
  i měřené úrovně. Zvukový záměr se neměnil.
- Samotná obnova EQ 2 stojí více času, 166 → 208 ms. Kontrola adres před
  dalšími zápisy vyžaduje další výměnu s FL. Velké pluginy mohou číst více
  dat, plná záloha má limit 16 384 parametrů. Shodné názvy a stejné rozložení
  neodliší dvě instance. Po chybě mohou předchozí dávky zůstat zapsané.
  Opakování po opravě adaptérů potvrdilo tento náklad (151 → 204 ms)
  i úsporu za celý postup (508 → 310 ms, 13/13). Samotná oprava adaptérů
  nepřinesla průkaznou změnu rychlosti. [Nové série](second-pass.md#replication-review-and-provenance)
  mají příponu `-adapters`. Další opakování po sjednocení kontrol
  (`-addresses`) naměřilo 493 → 278 ms za celý postup a 141 → 181 ms
  za samotnou obnovu. Záloha čtyř stop s osmi efekty trvala 357 → 169 ms.
  V opakování `-formats` vyšel celý postup 867 → 502 ms
  (13/13), samotná obnova 257 → 324 ms a záloha čtyř stop 531 → 269 ms
  (7/7). U všech sedmi měřených postupů zůstal průkazný rozdíl proti
  PR #44. Proti `2e62a72` žádný další časový přínos nevyšel.
  Po opravách adaptérů (`-contracts`) se znovu potvrdilo všech sedm
  celkových zrychlení proti PR #44. Celý postup u EQ 2 trval 546 → 333 ms
  (13/13), samotná obnova 179 → 224 ms a záloha čtyř stop 360 → 174 ms
  (7/7). Změny proti `0d75b85` zůstaly pod limitem. Agent dostal
  z EQ 2 správných 3 557 Hz i při záměrně zastaralé odpovědi na zápis.
  Po ztrátě odpovědi obnovilo všech pět variant adaptéru osm změněných
  ovladačů. Všech 114 hodnot 3x Osc souhlasilo s nezávislým čtením.
  Na `aba5410` prošla i šestá varianta se simulovanou odpovědí
  nepodporované metody přes skutečného klienta protokolu 2.
  V posledním opakování na nativním FL (`-rpc-count`) trvala záloha
  čtyř stop 372 → 179 ms a celý postup u EQ 2 456 → 300 ms (13/13).
  Samotná obnova trvala 137 → 201 ms. Všech sedm celkových časů
  splnilo kritéria proti PR #44. Oproti `ea8c09a` byl celý postup u EQ 2
  ve 12 ze 13 případů pomalejší, rozdíl mediánů 31 ms (+11,5 %)
  zůstal pod hranicí. Nativní FL posílá počet rovnou s parametry.
- Snímek EQ 2 zabírá 1 205 → 1 482 bajtů a přesně uchovává 17 → 36 hodnot
  z 36. U Limiteru jde o 1 229 → 1 339 bajtů a 16 → 18 z 18.
  [První měření 3x Osc](../benchmarks/osc-recall-initial.txt) odhalilo,
  že meziverze zaokrouhlila nepojmenovaný parametr 40 na nulu. Ve třech
  nových srovnáních se stejným výchozím stavem zůstalo po opravě všech
  114 hodnot přesných. Před měřením použijte čerstvý tovární 3x Osc.
- Úspora kontextu zvýšila medián CPU při 92 hledáních a dvou kontrolách
  stavu z 1 547 na 1 828 ms ve třech vzorcích. Nepřibyly výchozí závislosti.
- Samostatné opakování na vytíženém počítači u Jam neuspělo
  (13,11 → 13,16 s, 5/7), stejně jako jedna replikace skici
  (3 123 → 2 802 ms, 10/13). V další nezávislé zkoušce skica vyhrála
  13/13, ale ušetřila jen 12,4 %. Hodnocení mixu se v téže zkoušce
  prodloužilo ze 767 na 832 ms s překryvem mezikvartilových rozpětí.
  Na `6433d8e` další nezávislé měření potvrdilo zrychlení úpravy FLP
  (731 → 197 ms) a druhého scénáře Jam (4 692 → 3 385 ms). Skica opět
  vyhrála 13/13, ale se 14,83 % zůstala pod hranicí. Na `b3cc64a` další
  nezávislé měření opět překročilo hranici u skici (2 683 → 2 140 ms),
  Jam (4 299 → 3 098 ms) a FLP (718 → 189 ms). Celkový čas 18 volání
  agenta se průkazně nezměnil (2 225 → 2 174 ms, 7/13).
  Na `1430680` nezávislý test potvrdil FLP (696 → 172 ms), Jam
  (4 808 → 3 424 ms) a celou skicu (2 730 → 2 287 ms). První WAV
  samostatně ušetřil 10,8 %, pod předem určenou hranicí.
  Samostatná analýza hlasitosti i studený
  start včetně prvního hledání nesplnily limit. Změna vah vyhledávání
  pomohla FPC a zhoršila návrat změn. Sloučení čtení pro porovnání FLP
  porušilo kompatibilitu. Oba pokusy zůstaly mimo produkt.

[Pořadí před úpravami](second-pass.md#decision-log-before-product-edits)
bylo 1. nechtěné zápisy, 2. schvalování a zastaralý stav, 3. probuzení FL,
4. uložené projekty, 5. zálohy mixu a pluginů, 6. běžná skica, 7. Jam a DnB,
8. kontext a hledání, 9. start, 10. analýza a mastering, 11. instalace,
12. testy a CI. Četnost použití odhadujeme bez telemetrie.

V rozbaleném zdrojovém balíčku se v meziverzi `5ab853e` přes `pytest`
nenačetlo pět testů měření. Po přidání kořenového souboru s konfigurací
testů našly oba spouštěče na `4ddc1f2` stejných 5 350 případů. Všech pět testů
měření prošlo oběma způsoby. Po přidání 32 testů obnovy odpovídá všech
5 382 případů v balíčku sjednocení obou částí Windows CI bez duplicit.
Po doplnění 14 případů pro historii obě části opět pokryly přesně všech
5 396 testů. Při živé zkoušce na FL 26.2.3 po přerušeném ukládání zůstaly
po obou odmítnutích projekt i historie beze změny. Schválený zápis převzal
správnou verzi a návrat obnovil původní bajty.
Ověření vyžaduje místní mezipaměť uv
a příkaz `.venv/Scripts/python.exe scripts/check_sdist_tests.py`.

Na `205b68f` jednou selhalo souběžné načtení modelu na Windows a
na Ubuntu překročil dotaz nad 1 000 vzorky limit 25 ms. Příčina zůstala
neznámá. Při místním ověření obou verzí na Windows s Pythonem 3.10.22
i 3.12.10 prošlo všech sedm párů i 100 opakování načtení na každé verzi.
Zopakovat je lze příkazem `python scripts/check_runner_replay.py`.

Nejvíc zbývá získat ve vyhledávání, kde 28 ze 46 zadání nemělo správný
výsledek ani v první trojici. Dále ve studeném startu (celkem 2,41 → 2,61 s),
samostatné hlasitosti (1,16 → 1,02 s) a diagnostice občasného timeoutu.
Uvedené časy vymezují velikost problému, nezaručují budoucí úsporu.
Podrobnosti shrnuje [rozbor zbývajících možností](second-pass.md#unsuccessful-experiments-and-remaining-opportunities).
