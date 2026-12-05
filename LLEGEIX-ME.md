# Wittenberg — Llegeix-me

Wittenberg és una eina que, a partir d'una foto d'una **placa de Chladni**, estima a quina
**freqüència** s'ha fet vibrar la placa, i explica la física de les ones a qualsevol persona,
encara que no n'hagi estudiat mai.

Funciona **tota dins del teu ordinador**: no necessita internet, ni cap compte, ni cap
targeta gràfica especial. Quan l'arrenques, s'obre al navegador (Chrome, Edge, Firefox…)
com si fos una pàgina web, però no surt mai del teu ordinador.

Hi ha dues maneres de fer-la funcionar. **Si fas servir Windows, tria l'opció A**: és la més
fàcil i no cal instal·lar res.

| | Opció A — Carpeta portable | Opció B — Des del codi |
|---|---|---|
| Sistema | Windows 10 o 11 (64 bits) | Windows, macOS o Linux |
| Cal instal·lar alguna cosa? | No | Python 3.11 |
| Cal internet? | Només per descarregar-la | Per descarregar-la i la primera instal·lació |
| Dificultat | Doble clic | Copiar i enganxar unes quantes ordres |

Totes dues baixen els fitxers de la pàgina de **versions publicades** del projecte:
<https://github.com/pausimo32/Wittenberg/releases/latest>

---

## Opció A — Windows, sense instal·lar res (recomanada)

1. **Descarrega** el fitxer `Wittenberg-portable.zip` de la pàgina de versions publicades
   (l'enllaç de dalt), a l'apartat *Assets*. Ocupa força: deixa que acabi del tot.

2. **Descomprimeix-lo.** Fes clic amb el botó dret sobre el fitxer descarregat i tria
   **«Extreu-ho tot…»**. Tria on vols la carpeta (per exemple, l'Escriptori) i prem
   **«Extreu»**.

   > No l'obris fent doble clic a dins del `.zip` sense extreure'l: així no funciona.
   > Cal la carpeta descomprimida, que ocupa aproximadament 1 GB.

3. **Obre la carpeta `Wittenberg-portable`** i fes **doble clic** a `Wittenberg.bat`.

   Si Windows mostra un avís blau («Windows ha protegit l'ordinador»), és perquè el fitxer
   ve d'internet i no està signat. Prem **«Més informació»** i després **«Executa
   igualment»**. Només cal fer-ho la primera vegada.

4. S'obrirà una **finestra negra** (no la tanquis: és el programa funcionant) i, al cap d'uns
   segons, el navegador amb Wittenberg. La primera vegada pot trigar una mica més.

   Si el navegador no s'obre sol, obre'l tu i escriu aquesta adreça:
   **<http://127.0.0.1:8000>**

5. **Per tancar Wittenberg**, tanca la finestra negra.

Per tornar-lo a fer servir un altre dia, només cal repetir el pas 3.

La carpeta es pot copiar sencera a un llapis USB o a un altre ordinador amb Windows i
funciona igual. Copia sempre la carpeta **sencera**: les subcarpetes `app` i `python` no
funcionen per separat.

---

## Opció B — Des del codi (Windows, macOS o Linux)

Fes servir aquesta opció si no tens Windows o si vols veure o modificar el codi.

### Pas 1 — Instal·la Python 3.11

Descarrega'l de <https://www.python.org/downloads/release/python-3119/> (a baix de tot, a
*Files*, tria l'instal·lador del teu sistema).

- **Windows:** a la primera pantalla de l'instal·lador, marca la casella
  **«Add python.exe to PATH»** abans de prémer *Install Now*.
- **Ha de ser la versió 3.11.** Amb versions més noves (3.13, 3.14…) algunes peces del
  programa no s'instal·len. Si ja tens una altra versió de Python, no cal esborrar-la:
  poden conviure.

### Pas 2 — Descarrega el programa i el model

1. Entra a <https://github.com/pausimo32/Wittenberg>, prem el botó verd **«Code»** i tria
   **«Download ZIP»**. Descomprimeix-lo on vulguis (clic dret → «Extreu-ho tot…»).
2. A la pàgina de versions publicades, descarrega `wittenberg-model.zip`. Conté el **model
   entrenat**, la part del programa que ha après a reconèixer els patrons, que no es guarda
   amb el codi.
3. Descomprimeix `wittenberg-model.zip` **dins de la carpeta del programa** (la que conté el
   fitxer `tasks.py`). Fes clic amb el botó dret sobre el fitxer i tria **«Extreu-ho tot…»**.
   A la finestra que s'obre, prem **«Navega…»**, tria la carpeta del programa i prem
   **«Extreu»**. Vigila-ho: si no canvies la carpeta, Windows en crea una de nova amb el nom
   del fitxer i el programa no trobarà el model.

Comprova-ho: dins de la carpeta del programa hi ha d'haver `runs\latest.txt` i una carpeta
`runs\20260828-124602` amb un fitxer `model.pt` a dins.

### Pas 3 — Obre un terminal a la carpeta del programa

- **Windows:** obre la carpeta del programa a l'Explorador de fitxers, fes clic a la barra
  d'adreces de dalt, escriu `powershell` i prem Retorn.
- **macOS:** obre l'aplicació **Terminal**, escriu `cd ` (amb un espai al final), arrossega
  la carpeta del programa a dins de la finestra i prem Retorn.
- **Linux:** clic dret a la carpeta → «Obre en un terminal».

### Pas 4 — Instal·la les peces que necessita (només la primera vegada)

Copia les ordres, enganxa-les al terminal i prem Retorn després de cadascuna. La segona
descarrega les llibreries que necessita el programa (uns quants centenars de MB; un cop
instal·lades ocupen uns 2 GB) i pot trigar uns minuts: espera que torni a aparèixer la línia
per escriure.

**Windows:**

```powershell
py -3.11 -m venv .venv
```

```powershell
.venv\Scripts\python -m pip install -r requirements-app.txt
```

**macOS i Linux:**

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-app.txt
```

### Pas 5 — Arrenca Wittenberg

**Windows:**

```powershell
.venv\Scripts\python tasks.py app
```

**macOS i Linux:**

```bash
.venv/bin/python tasks.py app
```

El navegador s'obrirà a **<http://127.0.0.1:8000>**. Per tancar Wittenberg, torna al terminal
i prem **Ctrl + C** (o tanca la finestra del terminal).

Els altres dies només cal fer el pas 3 i el pas 5.

---

## Com es fa servir

- La pàgina s'obre en **francès**. Per canviar l'idioma, fes servir els botons **FR · ES ·
  CA** de dalt a la dreta: **CA** és el català. El navegador recorda l'idioma que triïs.
- A dalt hi ha el menú amb les seccions:
  - **Inici** — presentació del projecte.
  - **Analitzador** — puja o fes una foto d'un patró de Chladni i obtén una estimació de la
    freqüència.
  - **Experiment** — com es fa l'experiment de la placa i què s'hi veu.
  - **Dades** — les imatges amb què s'entrena el model; també permet afegir-ne de noves.
  - **Sobre el projecte** — el treball de recerca que hi ha darrere de Wittenberg.

> **Avís sobre el model actual.** El model inclòs s'ha entrenat amb imatges **sintètiques**
> (generades per ordinador), no amb fotos de plaques reals. Per això l'aplicació mostra un
> avís a les pàgines: les seves respostes serveixen per veure com funciona el mètode, però
> encara no són la mesura d'una placa real.

---

## Si alguna cosa no funciona

Els missatges del programa a la finestra negra o al terminal surten en **anglès**. Llegeix
l'última línia que comenci per `ERROR:`: sol dir exactament què passa.

| Què veus | Què vol dir i què has de fer |
|---|---|
| El navegador no s'obre | Obre'l tu i escriu <http://127.0.0.1:8000>. |
| El navegador diu que no pot connectar | La finestra negra (o el terminal) s'ha tancat. Torna a arrencar Wittenberg. |
| `address already in use` o `error while attempting to bind` | Ja hi ha un altre Wittenberg obert, o un altre programa fa servir el port 8000. Tanca l'altre Wittenberg. Si no n'hi ha cap, arrenca'l amb un altre port afegint `--port 8001` al final de l'ordre del pas 5 i obre <http://127.0.0.1:8001>. |
| `Wittenberg could not start. The message above says why.` | El text de just a sobre explica el problema. Busca'l en aquesta taula. |
| `no runs yet` o `points at … which does not exist` | No troba el model. Repeteix el pas 2 de l'opció B: `wittenberg-model.zip` s'ha de descomprimir dins de la carpeta que conté `tasks.py`. |
| `py` no es reconeix, o `No suitable Python runtime found` | Python 3.11 no està instal·lat. Fes el pas 1 de l'opció B. |
| `No matching distribution found for torch==2.6.0` | Estàs fent servir una versió de Python que no és la 3.11. Esborra la carpeta `.venv` i torna a fer el pas 4 copiant les ordres exactament (amb el `-3.11` o el `python3.11`). |
| La instal·lació del pas 4 s'atura amb un error de xarxa | Aquest pas necessita internet. Comprova la connexió i torna a executar la mateixa ordre: el que ja s'havia descarregat no es torna a baixar. |
| L'antivirus bloqueja `Wittenberg.bat` o `python.exe` | Són fitxers del programa i no són perillosos, però no estan signats. Demana a qui gestiona l'ordinador que permeti la carpeta. |

---

## Privadesa

- Wittenberg **no envia res a internet**. Només s'hi pot accedir des del mateix ordinador on
  s'executa; cap altre aparell de la xarxa el pot veure.
- Les fotos que analitzes a l'**Analitzador** no es guarden enlloc.
- Les fotos que afegeixes a la secció **Dades** es guarden dins de la mateixa carpeta del
  programa (a `data` i `drafts`). Si vols esborrar-les, esborra la carpeta del programa.

---

## Per a qui manté el projecte

Les dues descàrregues de la pàgina de versions publicades es generen des d'un ordinador de
l'equip amb el repositori instal·lat (`SETUP.md`):

- `Wittenberg-portable.zip` — `python tasks.py portable --out <carpeta fora del repositori>
  --force` i després comprimir la carpeta resultant.
- `wittenberg-model.zip` — `runs/latest.txt` i la carpeta de l'execució que indica, amb
  `model.pt` i `history.csv` a dins.

Cap d'aquests fitxers no es puja mai al repositori (regla 4 de `CLAUDE.md`): només es
publiquen com a fitxers adjunts d'una versió.
