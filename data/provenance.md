# Experimental data provenance

The dataset contains 27 numeric temperature readings from three experimental runs, with nine nominal axial positions in each run. Columns A, B and C in [temperatures.csv](experimental/temperatures.csv) represent the identical sensor order. The corresponding [power records](experimental/power.csv) preserve both readings for A and B. [Field-level metadata](experimental/provenance.json) distinguish sensor readings, measured electrical settings, nominal geometry and teaching-reference values.

| Evidence | Role |
| --- | --- |
| Original lab report p. 25, photographed Table 1 | Temperatures A and B, handwritten power alternatives, section material and nominal diameters |
| Original lab report pp. 26–27, notebook photographs | Temperatures and power for C, 36 and 53 W in handwritten calculations, four laboratory recipes |
| Original lab report pp. 8–11, apparatus figures and methods | Sensor grouping, 10 mm spacing, water cooling, schematic joins and operating procedure |
| Original lab report pp. 11–24 and companion workbook | Comparison targets for recomputed tables and figures, derived from the same observations |

The first A entry at T1 is overwritten. The adopted reading of 68.0 °C agrees with T9 = 32.4 °C and the handwritten mean drop of 4.45 K. The handwritten adjacent-drop columns are in B/A order. These drops are derived independently from the temperatures, including the 0.1 K difference in B. The handwritten C drops agree with the recorded C temperatures. One coordinate sketch and the apparatus schematic establish the 10 mm spacing. Crossed-out arithmetic is treated as an ambiguous calculation record. The exact circular area replaces the rounded handwriting for all recomputed quantities.

The baseline reuses the 36, 53 and 47 W convention. The full factorial set uses (36 or 37), (53 or 54), and 47 W. Those are electrical readings or recorded alternatives. The workbook's equivalent-power formulas provide a calculation cross-check. The lossless inverse models estimate drops in K directly.

The teaching schedule says copper, while the photographed specimen sheet identifies bronze in all sections. The apparatus is referred to as GUNT WL 372 in the report, and the handout control panel illustration labels WL 370. The nominal configuration is adopted from the specimen sheet and its geometry sketch. The specimen grade, exact geometry, serial plate, temperature calibration, actual clamp pressure, ambient temperature, cooling-water heat balance and time to steady state are unavailable. The 113 W/(m K) reference at 20 °C is a contextual figure from the specimen sheet.

The printed specimen records, handwritten notebook pages, supporting handout figures and workbook reside in the original course materials. The repository includes transcribed numeric observations and original analyses. The source documents and private audit are kept separately.

## Release cross-check

The revised release was checked against the supplied MEM222 report's primary notebook photographs (pp. 25–26), the companion workbook's `Πρωτογενή` range A15:E23 and power row B10:D10, and the original handout's nominal geometry. All 27 transcribed temperature values agree with the workbook. The photograph's overwritten first A entry and alternative power headings remain flagged; agreement among downstream records does not independently resolve them. No original course PDF or workbook is included in this public archive.
