# OpenFatigueGUI_CCX

**OpenFatigueGUI_CCX** ist eine grafische Open-Source-Oberfläche für die Betriebsfestigkeits- und Ermüdungsanalyse von **CalculiX**-Simulationsergebnissen (`.frd`, z. B. aus PrePoMax) auf Basis der Python-Bibliothek **pyLife**.

> **Hinweis zur Unabhängigkeit:** OpenFatigueGUI_CCX ist ein unabhängiges Open-Source-Projekt und steht in keiner offiziellen Verbindung zur Robert Bosch GmbH oder Bosch Research. Es nutzt die frei verfügbare Bibliothek *pyLife* (Apache-2.0) als Rechenkern.

---

## Funktionsumfang

* **CalculiX `.frd`-Parser (ASCII & Binär):** Liest Knoten, Elemente und beliebig viele lineare Einheitslastfälle (`STRESS`-Blöcke) direkt ein.
* **Lineare Spannungssuperposition:** Skaliert und überlagert Einheitslastfälle aus CalculiX mit mehrkanaligen Lastzeitreihen aus `.csv`-Dateien inklusive konfigurierbarer Blockwiederholungen (`Repeats`).
* **Vergleichsspannungshypothesen:**
  * Vorzeichenbehaftete von-Mises-Spannung nach Spur ($\text{tr}(\sigma)$)
  * Vorzeichenbehaftete von-Mises-Spannung nach betragsgrößter Hauptspannung ($\sigma_1 / \sigma_3$)
  * Betragsgrößte Hauptnormalspannung
* **Rainflow-Zählung & Mittelspannungskorrektur:**
  * 4-Punkt-Rainflow-Detektor (*pyLife*) mit geschlossener Residuenbehandlung nach **Clormann-Seeger**
  * Mittelspannungstransformation nach **FKM** (Mittelspannungsempfindlichkeit $m$), **Goodman** oder ohne Korrektur
  * Lineare Schadensakkumulation nach **Miner** (Elementar / Dauerfest, Haibach $k_2 = 2k_1 - 1$, benutzerdefinierte Neigung $k_2$)
* **Interaktive Visualisierung & Export:**
  * 3D-Netzansicht (*PyVista*) mit logarithmischer Farbskala, invertierter Lebensdauer-Skala (`Repeats_to_Failure`) und Hotspot-Markierung
  * Interaktives **Haigh-Diagramm** (inkl. Hover-/Klick-Inspektion einzelner Schwingspiele) und **Wöhlerlinien-Plot**
  * Export der Ergebnisse als `.vtu` (ParaView) und Top-10-Hotspot-Tabelle als `.csv`
  * Speichern und Laden kompletter Projekt-Setups (`.json`) sowie zweisprachige Oberfläche (Deutsch / Englisch)

---

## Installation & Voraussetzungen

Empfohlen wird Python 3.10 bis 3.12. Installiere die benötigten Abhängigkeiten über `pip` oder `uv`:

```bash
pip install numpy pandas scipy matplotlib pyvista pyvistaqt PySide6 pylife
```

### Programm starten

Stelle sicher, dass sich `translations.json` im selben Verzeichnis wie das Hauptskript befindet:

```bash
python OpenFatigueGUI_CCX_v0.35.py
```

---

## Format der CSV-Lastzeitreihe

Die CSV-Datei verwendet eine zweizeilige Kopfzeile:
1. **Zeile 1:** Anzahl der Wiederholungen (`Repeats`) für die jeweilige Lastspalte.
2. **Zeile 2:** Spaltennamen (z. B. `Time,Lastfall_1,Lastfall_2`).
3. **Ab Zeile 3:** Numerische Zeitreihenwerte (Lastfaktoren).

```csv
Repeats,1000,5000
Time,Lastfall_1,Lastfall_2
0.0,0.0,0.0
1.0,1.5,-0.5
2.0,-1.0,1.2
3.0,0.0,0.0
```

---

## Lizenz & Rechtliches

* **OpenFatigueGUI_CCX:** Lizenziert unter der **GNU General Public License v3.0 (GPL-3.0)** (siehe Datei `LICENSE`).
* **Drittanbieter-Bibliotheken:** Nutzt *pyLife* (Apache License 2.0), *PySide6* (LGPL v3 / GPL v3), *PyVista / VTK* (MIT / BSD-3-Clause) sowie *NumPy, SciPy, Pandas, Matplotlib* (siehe Datei `NOTICE`).
* **Haftungsausschluss:** Alle Berechnungsergebnisse sind durch qualifizierte Berechnungsingenieure eigenverantwortlich zu prüfen.
