"""Adapted from the C48 plotting example in coursework v3 Appendix C, p. 6.

Plot each of the six faces with a common symmetric RdBu_r colour scale and
one colour bar. Use the supplied cell corners and declare their source CRS
explicitly so the data can be drawn onto a global Robinson projection.
"""
import numpy as np


def plot_sfc_cs(lon, lat, values, label, title, output):
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    projection = ccrs.PlateCarree()
    fig, ax = plt.subplots(figsize=(11, 5.8), subplot_kw={"projection": ccrs.Robinson()})
    limit = np.max(np.abs(values)) or 1
    norm = Normalize(-limit, limit)
    for x, y, field in zip(lon, lat, values, strict=True):
        mesh = ax.pcolormesh(x, y, field, transform=projection, cmap="RdBu_r",
                             norm=norm, shading="flat", rasterized=True)
    ax.set_global()
    ax.coastlines(linewidth=0.45)
    ax.set_title(title)
    fig.colorbar(mesh, ax=ax, orientation="horizontal", pad=0.07, shrink=0.65, label=label)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
