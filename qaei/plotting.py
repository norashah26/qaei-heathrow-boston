"""Fuel map and diagnostics; supplied cubed-sphere helper is in course_plotting."""
from pathlib import Path

import numpy as np

from qaei.contrails import ContrailYear


def plot_fuel_grid(grid, path: Path, regional_path: Path | None = None) -> None:
    """Required GLOBAL fuel map and additional route detail, both using Cartopy.

    Fuel uses a rectangular 1° grid, so Appendix C's cubed-sphere helper is not
    applicable. That supplied function is preserved unchanged for ozone/PM maps.
    Zero fuel cells are masked white. Every plotted value is kg/km² per year.
    """
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.colors import Normalize
    import cartopy.crs as ccrs
    from qaei.gridding import LAT_EDGES,LON_EDGES
    values = np.ma.masked_less_equal(grid['fuel_density_kg_km2'].values,0)
    norm = Normalize(vmin=0,vmax=float(values.max()))
    for regional,target in [(False,path),(True,regional_path)]:
        if target is None:
            continue
        fig,ax = plt.subplots(figsize=(11,5.6),layout='constrained',
                              subplot_kw={'projection':ccrs.PlateCarree()})
        im = ax.pcolormesh(LON_EDGES,LAT_EDGES,values,transform=ccrs.PlateCarree(),
                           cmap='YlOrRd',norm=norm,shading='flat',rasterized=True)
        ax.coastlines(resolution='110m',linewidth=.6,color='#4b5563')
        if regional:
            ax.set_extent([-80,10,35,62],crs=ccrs.PlateCarree())
        else:
            ax.set_global()
        gl = ax.gridlines(draw_labels=True,linewidth=.4,alpha=.35)
        gl.top_labels=False;gl.right_labels=False
        ax.set_title('Heathrow–Boston: annual basic cruise fuel burn',loc='left',
                     fontsize=13,fontweight='bold',pad=14)
        cb=fig.colorbar(im,ax=ax,orientation='horizontal',pad=.09,shrink=.8)
        cb.set_label('Annual fuel burned per cell area (kg km$^{-2}$)')
        fig.text(.01,-.035,'730 flights/year · 1° × 1° grid · provisional mission assumptions · white = zero fuel',
                 fontsize=9,color='#4b5563')
        fig.savefig(target,dpi=200,bbox_inches='tight')
        plt.close(fig)


def plot_monthly_ef(series: ContrailYear, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    month_ids = series.time.astype("datetime64[M]")
    months = np.unique(month_ids)
    positive, negative, net = [], [], []
    for month in months:
        ef = series.ef_j[month_ids == month]
        positive.append(2 * ef[ef > 0].sum() / 1e15)
        negative.append(2 * ef[ef < 0].sum() / 1e15)
        net.append(2 * ef.sum() / 1e15)
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    x = np.arange(len(months))
    ax.bar(x, positive, color="#c65c3d", label="Positive EF (warming)")
    ax.bar(x, negative, color="#477d9d", label="Negative EF (cooling)")
    ax.plot(x, net, "o-", color="#242b32", lw=1.4, label="Net EF")
    ax.axhline(0, color="#333333", lw=.8)
    ax.set_xticks(x, [str(m)[-2:] for m in months])
    ax.set_xlabel("Month of 2019")
    ax.set_ylabel("Monthly contrail energy forcing (10$^{15}$ J)")
    ax.set_title("Prescribed ATLANTIC contrail archive: 2019", loc="left",
                 fontweight="bold", pad=16)
    ax.legend(frameon=False, ncols=3, loc="upper center", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(.01, -.045,
             "One round trip daily; return EF equals outward EF. Archive endpoint differs from BOS; see README.",
             fontsize=9, color="#4b5563")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
