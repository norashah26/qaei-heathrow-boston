"""Generate the basic and advanced coursework outputs."""
from __future__ import annotations

import argparse
import json
import csv
from pathlib import Path

from qaei.contrails import load_year, summarize, write_daily_csv, write_monthly_csv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data", type=Path, nargs="?", default=Path(__file__).resolve().parent / "data",
        help="root containing QAEI_Contrails, Emissions and GC_Output (default: data beside main.py)",
    )
    parser.add_argument("--stage", choices=["both", "basic", "emissions", "gridding", "climate", "prepare-contrails", "contrails"], default="both")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, default=Path(__file__).parent / "config/legacy_basic.json")
    parser.add_argument("--climate-config", type=Path, default=Path(__file__).parent / "config/climate_basic.json")
    parser.add_argument("--departure", default="2019-01-01T09:00:00Z", help="UTC departure for prepared contrail inputs")
    parser.add_argument("--spacing-km", type=float, default=10., help="maximum prepared waypoint spacing")
    parser.add_argument("--plot", action="store_true", help="also create a monthly EF diagnostic figure")
    args = parser.parse_args()
    if not args.data.is_dir():
        parser.error(f"Data directory not found: {args.data}. Run python3 main.py path/to/data.")
    if args.stage in ("both", "basic"):
        from qaei.assessment import write_basic, write_both

        impact_config = Path(__file__).parent / "config/impact_basic.json"
        config = json.loads(args.config.read_text())
        climate = json.loads(args.climate_config.read_text())
        impact = json.loads(impact_config.read_text())
        if args.stage == "basic":
            output = args.output or Path("Results_Basic")
            write_basic(args.data, output, config, climate, impact)
            print(f"Basic assessment written to {output.resolve()}")
            return

        from qaei.saved_cocip import load_saved_pairs

        output = args.output or Path.cwd()
        try:
            rows = load_saved_pairs(args.data, config)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(f"Verified {len(rows)} saved daily CoCiP pairs.")
        write_both(args.data, output, config, climate, impact, rows)
        print(f"Results_Basic and Results_Advanced written to {output.resolve()}")
        return
    if args.output is None:
        args.output = Path({'emissions':'Stage_Emissions','gridding':'Stage_Gridding',
                            'climate':'Stage_Climate','prepare-contrails':'Stage_ContrailInputs'}.get(args.stage,'Stage_Contrails'))
    if args.stage in ('climate','prepare-contrails'):
        from qaei.emissions import calculate
        config=json.loads(args.config.read_text())
        series=load_year(args.data)
        if args.stage=='prepare-contrails':
            from qaei.contrail_inputs import write_prepared_inputs
            inventory=write_prepared_inputs(config,series,args.output,args.departure,args.spacing_km)
            (args.output/'config_used.json').write_text(json.dumps(config,indent=2)+'\n')
            print(json.dumps({'status':'inputs prepared; no contrail simulation performed','files':inventory},indent=2))
            return
        from qaei.climate import calculate_climate,contrail_ef_to_tco2e
        parameters=json.loads(args.climate_config.read_text())
        emissions=calculate(config)
        result=calculate_climate(emissions,series,parameters)
        args.output.mkdir(parents=True,exist_ok=True)
        (args.output/'climate_summary.json').write_text(json.dumps(result,indent=2)+'\n')
        (args.output/'config_used.json').write_text(json.dumps(config,indent=2)+'\n')
        lines=['# PARTIAL BASIC GWP100: annual operations; units tCO2e',
               '# SAF contrail response is unknown; fixed-EF case is a separate conditional calculation.']
        for scenario in ('BAU','SAF','SAF_restricted_case_holding_contrail_EF_fixed'):
            for component,value in result[scenario].items():
                if component=='note': continue
                lines.append(f'{scenario}.{component}_tco2e = {value:.12g}' if value is not None
                             else f'{scenario}.{component}_tco2e = UNDEFINED')
        (args.output/'numerical.dat').write_text('\n'.join(lines)+'\n')
        ratio=result['contrail_accounting']['distance_scaling_ratio']
        with (args.output/'daily_contrail_climate.csv').open('w',newline='') as stream:
            writer=csv.writer(stream)
            writer.writerow(['time_UTC','native_outward_EF_J','EF_J_per_km','distance_scaled_round_trip_EF_J','distance_scaled_round_trip_tCO2e'])
            for time,ef in zip(series.time,series.ef_j,strict=True):
                writer.writerow([str(time)+'Z',ef,ef/series.distance_km,ef*ratio*2,
                                 contrail_ef_to_tco2e(ef*ratio*2,parameters)])
        print(json.dumps(result,indent=2))
        return
    if args.stage in ("emissions","gridding"):
        from qaei.emissions import calculate, sensitivity
        config = json.loads(args.config.read_text())
        result = calculate(config)
        sensitivity_rows = sensitivity(config)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "emissions_summary.json").write_text(json.dumps(result, indent=2) + "\n")
        (args.output / "config_used.json").write_text(json.dumps(config, indent=2) + "\n")
        with (args.output / "sensitivity.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(sensitivity_rows[0]))
            writer.writeheader(); writer.writerows(sensitivity_rows)
        lines = ["# PARTIAL BASIC CRUISE EMISSIONS; provisional inputs, see emissions_summary.json",
                 "# NOx mass basis: NO2; nvPM method provisional; SAF nvPM mass unspecified"]
        for scenario, totals in result['annual'].items():
            lines += [f"{scenario}.annual.{key} = {value:.12g}" if value is not None
                      else f"{scenario}.annual.{key} = UNDEFINED" for key,value in totals.items()]
        (args.output / "numerical.dat").write_text("\n".join(lines) + "\n")
        if args.stage == 'gridding':
            from qaei.gridding import build_grid
            from qaei.plotting import plot_fuel_grid
            import numpy as np
            grid,crossings = build_grid(config,result)
            grid.to_netcdf(args.output/'annual_cruise_grid.nc')
            np.savetxt(args.output/'route_grid_crossings.csv',crossings,delimiter=',',
                       header='longitude_deg,latitude_deg',comments='')
            diagnostics = {
                'annual_fuel_kg':result['annual']['BAU']['fuel_kg'],
                'gridded_fuel_kg':float(grid['fuel_kg'].sum()),
                'density_integrated_fuel_kg':float((grid['fuel_density_kg_km2']*grid['cell_area_km2']).sum()),
                'occupied_horizontal_cells':int((grid['fuel_density_kg_km2'].values>0).sum()),
                'maximum_fuel_density_kg_km2':float(grid['fuel_density_kg_km2'].max()),
                'occupied_altitude_bounds_m':grid['altitude_bounds'].values.tolist(),
                'grid_shape_altitude_lat_lon':list(grid['fuel_kg'].shape),
                'fuel_distribution':'uniform per distance; identical reverse-leg distribution',
                'status':'partial basic gridded cruise emissions; atmospheric impacts not included'}
            (args.output/'grid_checks.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
            plot_fuel_grid(grid,args.output/'Fuelburn.png',args.output/'Fuelburn_route_detail.png')
            print(json.dumps(diagnostics,indent=2))
            return
        print(json.dumps(result, indent=2))
        return
    series = load_year(args.data)
    result = summarize(series)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "contrail_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    write_daily_csv(series, args.output / "daily_contrails.csv")
    write_monthly_csv(series, args.output / "monthly_contrails.csv")
    if args.plot:
        from qaei.plotting import plot_monthly_ef
        plot_monthly_ef(series, args.output / "monthly_energy_forcing.png")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
