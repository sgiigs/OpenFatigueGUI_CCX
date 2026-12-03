# OpenFatigueGUI_CCX

[🇩🇪 Deutsch](#deutsch) | [🇬🇧 English](#english)

---

<a name="deutsch"></a>
## 🇩🇪 Deutsch

**OpenFatigueGUI_CCX** ist eine Open-Source-Desktop-Anwendung für Betriebsfestigkeits- und Lebensdaueranalysen (Fatigue Analysis) auf Basis von Finite-Elemente-Ergebnissen aus **CalculiX (`.frd`)** und **Ansys MAPDL (`.rst`)**.

### Voraussetzungen
* **Python 3.12** (zwingend erforderlich)
* **[uv](https://astral.sh)** (Python-Paket- und Umgebungsmanager)

### Hauptfunktionen
* **FE-Import:** Schnelles Einlesen von binären und ASCII `.frd`-Dateien (CalculiX) sowie binären `.rst`-Dateien (Ansys) inklusive automatischer Bauteilerkennung (`.inp` / `.dat` / `.cdb`).
* **Last- & Kollektiv-Verarbeitung:**
  * Import mehrerer Lastzeitreihen (`.csv`, `.xlsx`) sowie von **Markov-Matrizen** (Range/Amplitude × Mean) und **Rainflow-Matrizen** (From × To).
  * Lineare Superposition sowie 1D- und 2D-Interpolation (stückweise linear, PCHIP-Spline, bilinear, trianguliert) für nichtlineare Last-Spannungs-Pfade.
  * 4-Punkt-Rainflow-Zählung mit Clormann-Seeger-Residuenschließung (beschleunigt durch Numba-JIT & Multiprocessing).
* **Nachweiskonzepte & Normen:**
  * **FKM-Richtlinie:** Grundwerkstoff (Kap. 3/4) inkl. automatischer Stützzahlberechnung $n_\sigma$ aus dem FE-Spannungsgradienten, statischem Nachweis ($n_{pl}$, $\sigma_{SK}$) und Schweißnaht-FAT-Klassen (Kap. 5).
  * **DNV-RP-C203:** Integrierte Datenbank für Schweißnaht-Detailkategorien (In Air, Seawater CP, Free Corrosion) und DFF-Faktoren.
  * **Örtliches Dehnungskonzept:** Manson-Coffin-Basquin mit Smith-Watson-Topper ($P_{SWT}$) und Neuber-Kerbdehnungskorrektur.
  * **Spannungshypothesen:** Vorzeichenbehaftete von-Mises-Spannung (Spur / Hauptspannung), maximale Hauptspannung sowie **Critical-Plane-Methode**.
  * **Schweißnaht Hot-Spot-Auswertung:** Interaktives Picken im 3D-Modell nach IIW/DNV-Regeln (Typ A & Typ B) inkl. Zeitreihen-Lebensdauerberechnung.
* **Interaktive Visualisierung & Export:**
  * 3D-Ergebnisdarstellung (PyVista/VTK) für Schädigung $D$, Auslastung $a_{BK}$, ertragbare Durchläufe, statische Auslastung und Variantenvergleiche ($\Delta a_{BK}$).
  * Interaktive Diagramme: Haigh-Diagramm, Wöhlerlinie, Rainflow-Matrix, Schädigungs-Zeitverlauf $D(t)$ und Lastzeitreihen.
  * Export als **zweisprachiger PDF-/HTML-Report (DE/EN)**, ParaView-Netz (`.vtu`), Hotspot-Tabelle (`.csv`), Markov-/Rainflow-Matrix und Ergebnisarchiv (`.npz`).

### Installation & Start (mit `uv` & Python 3.12)

1. Repository klonen oder herunterladen:
   ```bash
   git clone https://github.com/sgiigs/OpenFatigueGUI_CCX.git
   cd OpenFatigueGUI_CCX
   ```

2. Virtuelle Umgebung mit **Python 3.12** erstellen und Pakete über **`uv`** installieren:
   ```bash
   uv venv --python 3.12
   uv pip install -r requirements.txt
   ```

3. Programm über `uv` starten:
   ```bash
   uv run OpenFatigueGUI_CCX.py
   ```

---

<a name="english"></a>
## 🇬🇧 English

**OpenFatigueGUI_CCX** is an open-source desktop application for structural fatigue and service-life analysis based on Finite Element results from **CalculiX (`.frd`)** and **Ansys MAPDL (`.rst`)**.

### Requirements
* **Python 3.12** (strictly required)
* **[uv](https://astral.sh)** (Python package and environment manager)

### Key Features
* **FE Result Import:** High-performance parser for binary and ASCII `.frd` files (CalculiX) and binary `.rst` files (Ansys), including automatic component/part detection from `.inp`, `.dat`, or `.cdb` files.
* **Load & Spectrum Processing:**
  * Multi-block import of load time histories (`.csv`, `.xlsx`), **Markov matrices** (Range/Amplitude × Mean), and **Rainflow matrices** (From × To).
  * Linear superposition as well as 1D and 2D interpolation (piecewise linear, PCHIP spline, bilinear, triangulated) for nonlinear load-stress paths.
  * 4-point rainflow cycle counting with Clormann-Seeger residual closing (accelerated via Numba JIT & multiprocessing).
* **Assessment Codes & Methods:**
  * **FKM Guideline:** Base material assessment (Ch. 3/4) including nodal stress gradient support factor $n_\sigma$, static utilization proof ($n_{pl}$, $\sigma_{SK}$), and welded joint FAT classes (Ch. 5).
  * **DNV-RP-C203:** Built-in database of weld detail categories (In Air, Seawater CP, Free Corrosion) and Design Fatigue Factors (DFF).
  * **Local Strain-Life Approach:** Manson-Coffin-Basquin with Smith-Watson-Topper ($P_{SWT}$) damage parameter and Neuber notch strain correction.
  * **Multiaxial Hypotheses:** Signed von Mises stress (trace / principal stress sign), maximum principal stress, and **Critical Plane** analysis.
  * **Weld Hot-Spot Evaluation:** Interactive 3D path picking according to IIW/DNV rules (Type A & Type B) with transient fatigue life calculation.
* **Interactive Visualization & Export:**
  * 3D result viewer (PyVista/VTK) for damage $D$, utilization $a_{BK}$, repeats to failure, static utilization, and design variant comparison ($\Delta a_{BK}$).
  * Interactive plots: Haigh diagram, S-N / strain-life curve, Rainflow matrix, cumulative damage time history $D(t)$, and load time series.
  * Export **bilingual PDF/HTML reports (DE/EN)**, VTK meshes (`.vtu`), top-10 hotspot tables (`.csv`), Markov/Rainflow matrices, and compressed result archives (`.npz`).

### Installation & Usage (with `uv` & Python 3.12)

1. Clone or download the repository:
   ```bash
   git clone https://github.com/sgiigs/OpenFatigueGUI_CCX.git
   cd OpenFatigueGUI_CCX
   ```

2. Create a **Python 3.12** virtual environment and install dependencies using **`uv`**:
   ```bash
   uv venv --python 3.12
   uv pip install -r requirements.txt
   ```

3. Run the application via `uv`:
   ```bash
   uv run OpenFatigueGUI_CCX.py
   ```

---

## Disclaimer & License / Haftungsausschluss & Lizenz

* **License:** This project is licensed under the **GNU General Public License v3.0 (GPL-3.0)**.
* **Independence Notice:** `OpenFatigueGUI_CCX` is an independent open-source project and is not affiliated with Robert Bosch GmbH, Bosch Research, or ANSYS, Inc. It utilizes open-source libraries including *pyLife* (Apache-2.0) and *ansys-mapdl-reader* (MIT).
* **Disclaimer:** Provided without warranty of any kind. All fatigue and structural integrity results must be independently verified by a qualified engineer.

* ![screenshoot 1](/pic1.png)
* ![screenshoot 2](/pic2.png)
* ![screenshoot 3](/pic3.png)
* ![screenshoot 4](/pic4.png)
* ![screenshoot 5](/pic5.png)
* ![screenshoot 6](/pic6.png)
* ![screenshoot 7](/pic7.png)
* ![screenshoot 8](/pic8.png)
* ![screenshoot 9](/pic9.png)
* ![screenshoot 10](/pic10.png)
