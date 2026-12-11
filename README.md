# QAEI coursework assessment · legacy Heathrow–Boston

Run from this directory with Python 3.12. Install the pinned dependencies once,
then point the command at the folder containing the course data:

```sh
python3 -m pip install -r requirements-lock.txt
python3 main.py path/to/data
python3 -m pytest -q
```

Use the replacement downloads to populate those directories:

- Emissions/ATLANTIC.nc
- GC_Output/atlantic_data_v2.npz, base_data_v2.npz, c48_grid.nc4 and Population_2015_c48.nc
- QAEI_Contrails/ATLANTIC_01.npz through ATLANTIC_12.npz

In the local VS Code project, **Run Python File** on main.py uses the
data folder beside the script when no argument is passed. You can also
pass the course data directory explicitly as shown above.

The command writes Results_Basic and Results_Advanced in the current
directory. It reads the 365 saved CoCiP pairs in saved_cocip/ and regenerates
the advanced outputs locally. It checks the file checksum, mission config
and match to the supplied course archive before writing either directory.
The basic SAF column holds archive contrail forcing fixed. The advanced
SAF column uses the paired CoCiP result. The course data stay outside the
code bundle. Use --stage basic for a basic-only run or cocip_year.py to
rerun the CoCiP simulations with ERA5.

## Read the code in calculation order

| Set | Start here | Course reference |
| --- | --- | --- |
| 1. Cruise fuel and emissions | `qaei/mission.py` and `qaei/emissions.py` for one-leg fuel, average per-engine flow and annual emissions. `qaei/gridding.py` makes the 1° × 1° × 100 m fuel inventory. | T1 pp. 6–12 and 17–22, T2 pp. 3–5 |
| 2. Composition | `load_composition` and the scaling at the start of `health_and_composition` in `qaei/assessment.py`. Follow baseline subtraction, NOx scaling and unit conversions. The six-face map helper in `qaei/course_plotting.py` follows the supplied Appendix C example, adapted to the actual cell corners. | T2 pp. 13–23, v3 pp. 5–6 |
| 3. Contrails | `load_year` and `summarize` in `qaei/contrails.py`. Follow the 365 outward energy-forcing values and the return-leg approximation. | v3 pp. 5–6, T3 p. 21 |
| 4. Climate, mortality and costs | `qaei/climate.py`, then the mortality terms and `evaluate` in `qaei/assessment.py`. Follow the signed CO2 equivalents, population-based deaths and five damage components. | T2 p. 24, T4 pp. 4–15 |

For a smaller check, run `python3 main.py path/to/data --stage emissions`
and divide conventional annual fuel by 730. Expect about 15,234 kg per leg.
Then check that annual cruise CO2 in kg equals 3.16 times annual fuel in kg.

## Calculation and assumptions register

- **Mission.** Tutorial 1 pp. 6–12, 17, 21–22. Great-circle cruise, 11 km and
  no wind. Use the energy form of Breguet: fuel = arrival mass ×
  expm1(g × distance / (efficiency × heating value × L/D)). Arrival mass
  includes payload and reserve. Engine-reference fuel flow is half the
  aircraft flow. Multiply the cruise EI by total aircraft fuel. All annual
  totals cover 365 daily round trips. The cruise settings and provisional
  particle interpolation are documented in config/legacy_basic.json.
- **Composition.** Specification pp. 4–6. Subtract baseline from case in
  float64. Scale by annual route NOx / 28,100,000 kg on the NO2 mass basis.
  Direct inventory integration gives 27.9808 Gg/year, about 0.42% below the
  specified reference. A denominator sensitivity changes the perturbations
  by about 0.43%. Sum the ozone mass difference directly and divide kg by
  1e9 for Tg. Convert mol/mol to pptv by 1e12 and µg/m³ to ng/m³ by 1e3.
- **Mortality.** Tutorial 4 pp. 5–7. Each cell contributes population ×
  eligible fraction × baseline deaths per person-year × expm1(beta × delta
  exposure). PM uses beta = ln(1.01) per µg/m³, the tutorial's 65% age-30+
  share and 0.007 per year. Ozone uses beta = ln(1.14)/10 per ppbv and the
  tutorial's 490 respiratory deaths per million per year applied to total cell
  population. Signed cell changes are retained. The assessment uses annual-mean surface ozone
  as the exposure proxy for the tutorial’s MDA8 metric. The population file is 2015, and uniform
  mortality and eligibility factors are course-level approximations.
- **Climate.** Tutorial 2 p. 24 and Tutorial 4 p. 4. CO2 is 1:1 by mass,
  NOx uses 34.7 kg CO2e/kg NO2, and the signed contrail energy is converted
  to tCO2e using the course GWP100 method. Return flight EF mirrors outward
  EF and follows the archive EF/km convention. The archived endpoint is about
  123 km north of BOS. The basic run uses the supplied trajectory to follow
  the coursework archive method. The advanced run uses the Tutorial 1
  coordinates for Boston Logan. The comparison therefore reflects trajectory
  and unspecified original run settings as well as the CoCiP implementation.
- **Valuation.** Tutorial 4 pp. 13–14 illustrates 17.1m 2024 USD per
  statistical life and 226 2024 USD per tCO2e. A uniform VSL is applied
  globally. Multiplying all CO2-equivalent impacts by the SCC is the course
  metric approximation. For a reproducible comparison use the EIA 2024
  Gulf Coast spot benchmark (2.338 USD per US gal) and assume 0.80 kg/L.
  This yields 0.772 USD/kg. The spot benchmark represents a price scenario.
  EIA series via FRED: https://fred.stlouisfed.org/data/AJFUELUSGULF
- **SAF.** Same cruise fuel mass and direct CO2 EI, 0.95× NOx, 0.5× nvPM
  number, sulphur-free, double the fuel price. No lifecycle CO2 factor is
  specified. SAF nvPM mass is undefined. The NOx response represents
  NOx-mediated ozone and secondary PM changes. Direct nvPM and sulphate
  impacts need additional response information. The basic accounting case
  holds signed contrail EF fixed while the true SAF response is unresolved.

Check course AI-use and disclosure requirements with the lecturer. These
calculations and source files should be reviewed before submission.

## Verification and decision sensitivity

The replacement atmospheric archives' cell areas match the grid exactly.
Population counts equal density × cell area and sum to 7.3493 billion.
The 12 replacement contrail archives are byte-identical to the earlier copies.
An independent one-leg fuel spot check gives 15,233.57 kg. Integrating the
mapped density over cell areas recovers 11,120,510.36 kg per year. The
36-test suite covers the existing calculation stages and new composition
unit and mortality checks. The three generated maps were visually inspected.

In the fixed-EF case the avoided environmental damage is USD 3.133m/year
and the additional fuel cost is USD 8.586m/year, both in 2024 dollars.
At these prices and under the same health and climate valuations, the
additional avoided damage needed for break-even is USD 5.452m/year. If
supplied entirely by a change in contrails, that is about 24,126 tCO2e/year
of additional avoided contrail impact. This is an economic threshold.

## Tutorial 3 one-flight CoCiP pilot

Open cocip_pilot.py in VS Code and use Run Python File, or choose
**Tasks: Run Task → Run QAEI CoCiP one-flight pilot**. The terminal prints
the four stages. From the project directory the equivalent command is
`python3 cocip_pilot.py`.

1. Prepare the A321neo at 09:00 UTC on 7 January 2019, with cruise
   waypoints spaced by at most 10 km along the great-circle track to BOS.
   This date has the largest positive EF in the course archive and is a
   pilot case. The archived path itself is different from this BOS track.
2. Cache the shared ERA5 pressure fields and top-of-atmosphere radiation.
   The pilot uses native 0.25° horizontal spacing, 125–400 hPa pressure
   levels, pressure fields every two hours and hourly radiation. The
   subset spans 08:00 UTC on 7 January to 00:00 UTC on 8 January. The
   first download reads global chunks and may take several minutes.
3. Run pyContrails CoCiP twice with the same path, mass, fuel flow, weather,
   heating value and water EI. SAF uses half the conventional particle
   number EI. The 10-minute model step, eight-hour maximum age and native
   ERA5 humidity are pilot settings. The code checks that CoCiP retained
   each supplied EI, and it rejects missing weather and non-finite EF.
4. Read Pilot_CoCiP/summary.json and the two segment CSVs. Positive EF
   means net warming and negative EF means net cooling. The code checks
   the flight sum against the sum of the plume-evolution EF. The result is
   for one outward flight under these assumptions.

Weather source: https://github.com/google-research/arco-era5
CoCiP reference: https://py.contrails.org/notebooks/run-cocip-on-flight.html

### One-flight sensitivity in VS Code

Open cocip_sensitivity.py and select **Run Python File**. It adds weather
through 04:00 UTC on 8 January to cover the 12-hour case and uses the same
extended weather for all five pairs. It compares 4, 8 and 12-hour maximum
plume ages at native humidity, and tests 1/1.05 and 1/0.95 multipliers on
specific humidity with the original 8-hour cap. The latter are sensitivity
perturbations. Each pair uses the same multiplier for both fuels.

The comparison CSV and per-case segment files are in Pilot_CoCiP_Sensitivity.
The reduction is 100 × (conventional EF − SAF EF) / conventional EF for
positive conventional net EF. The script also saves the absolute difference
in TJ because a low conventional EF can produce a large percentage change.

### Four-date seasonal pilot in VS Code

Open cocip_seasons.py and select **Run Python File**. This runs conventional
and SAF for 7 January, April, July and October 2019 at 09:00 UTC. January
retains the earlier pilot date, chosen for a strong archive warming signal.
The other dates follow the same day-of-month rule, chosen before reviewing
their archive forcing. This provides four illustrative weather cases.

All flights use the same great-circle track to Boston Logan, aircraft inputs,
10-minute integration, 12-hour maximum plume age and unadjusted ERA5 humidity.
The data use two-hourly pressure fields and hourly radiation. Weather varies
by date and is shared within each pair. SAF has half the particle number EI.
The comparison CSV reports conventional minus SAF in TJ, with a positive
number indicating a decrease in net forcing and a negative number indicating
an increase. Percent reductions are reported when conventional EF is positive.
No annualisation is applied.

### Full 2019 CoCiP run in VS Code

Use **Tasks: Run Task → Run QAEI CoCiP full year**, or run
`./.venv/bin/python3 -u cocip_year.py data` in the integrated terminal.
The runner keeps the seasonal settings: 10-minute integration, native
ERA5 humidity, 12-hour maximum plume age, and one outward departure
per day at 09:00 UTC. Meteorology is shared within each fuel pair. It first
uses any cached seasonal weather, then downloads regional time windows for
the remaining dates. The download can take hours.

The terminal reports completed pairs out of 365. Each completed pair has a
checkpoint in ../../work/cocip_annual/checkpoints. Rerunning the command
resumes dates without a checkpoint. The run records failures in retry.json
after each pass. Pilot weather caches are retained, and successfully used
working weather for other dates is cleared to limit disk use.

When all dates are complete, the runner doubles all outward-flight signed
energy forcing to match the basic course return-leg convention. It writes
Results_Advanced/numerical.dat, the three required maps, daily_contrails.csv
and comparison.json. The comparison tracks the basic archive endpoint
difference and preserves the same health, fuel-price and valuation inputs.

### Annotated Tutorials 1–3 (Print.pdf)

- **PDF pp. 6–10, 17, 21–22.** Great-circle distance, Mach/ISA speed,
  Breguet cruise fuel burn, the legacy load factor, the A321neo engine card,
  and per-engine BFFM2 for NOx follow the annotated workflow. The coursework
  cruise-only boundary governs the LTO example on p. 5. The run additionally
  records water at 1.24 kg/kg fuel and fuel sulphur at the illustrative
  600 ppm by mass for conventional fuel and zero for SAF. The sulphur
  inventory does not specify the split between SO2 and sulphuric acid.
- **PDF pp. 12–14.** The printed slide allows BFFM2-style interpolation or
  MEEM, and the notes favour MEEM. The graded basic-method table in v3 p. 1
  lists BFFM2 for nvPM and MEEM as an advanced emissions alternative.
  The project uses the documented basic particle interpolation with
  CoCiP as its advanced set. Using MEEM for the CoCiP particle inputs
  would require rerunning the annual pairs.
- **PDF pp. 25–47.** Grid allocation uses exact great-circle cell crossings.
  Baseline subtraction uses the supplied C48 GEOS-Chem arrays and the 28.1
  Gg NOx reference. The course examples for two daily round trips, LTO, and
  column ozone in Dobson units are instructional. V3 specifies one daily
  round trip and global ozone burden in Tg. The two population-weighted
  exposures are included in numerical.dat.
- **PDF pp. 63–69.** The advanced run uses the flight fields on p. 64
  and ARCO ERA5 on p. 65. The earlier hand-worked plume exercises explain
  the physics covered by the selected CoCiP model. For p. 67, the main
  run writes monthly signed EF in GJ per km per flight for the basic
  archive and both CoCiP fuels. Basic EF uses the archive distance,
  while CoCiP uses the Boston Logan route distance. For p. 69,
  numerical.dat gives the dimensionless contrail-to-direct-CO2 GWP100
  ratio in addition to the required contrail tCO2e. It is the signed
  contrail equivalent mass divided by the corresponding direct CO2
  mass in tonnes. The course uses the same radiative efficacy in both forms.

### Lecturer clarification on nvPM

Seb confirmed by email that the documented basic nvPM interpolation is
acceptable for this coursework because the advanced component is contrail
estimation. He left the SAF nvPM mass treatment to the student, provided the
choice is justified.

The main assessment specifies a 50% reduction in particle number and leaves
SAF nvPM mass unquantified. Particle mass equals particle count multiplied by
mean mass per particle. The scenario gives no change in mean mass per
particle or size distribution. As an illustrative sensitivity, holding mean
particle mass fixed would halve the conventional annual mass from 72.17 kg
to 36.08 kg. This sensitivity is separate from the main estimate. CoCiP uses
the number EI, and the course composition and damage calculations supply
no direct nvPM mass response, so this extra assumption would change the
reported inventory only.
