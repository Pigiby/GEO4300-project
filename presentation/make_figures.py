"""Figures for presentation_group_project.tex."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "measurements"
OUT = ROOT / "presentation" / "figures"
OUT.mkdir(exist_ok=True)

C1, C2, C3 = "#2C6FB7", "#D1495B", "#6B6B6B"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False,
                     "axes.spines.right": False})


def load(folder, name):
    df = pd.read_csv(DATA / folder / f"{name}.csv")
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.set_index("time").sort_index()["value"].rename(name)


heights = [41, 51, 61, 71, 81, 91, 102]
wind = pd.concat([load("wind", f"wind_speed_{h}m") for h in heights], axis=1)
wind.columns = heights
wind[wind < 0] = np.nan

dU = (wind[102] - wind[41]).rename("dU")
TAU = 0.2  # WNS threshold tau (m/s), current choice
S = (dU < -TAU).astype(float).where(dU.notna())

# ---- Figure A: histogram of dU --------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 4.2))
bins = np.arange(-6, 6.01, 0.1)
ax.hist(dU.dropna(), bins=bins, color=C1, alpha=0.85)
ax.hist(dU[dU < -TAU].dropna(), bins=bins, color=C2, alpha=0.95,
        label=f"WNS: $\\Delta U<-\\tau$, $\\tau={TAU}$ m/s ({S.mean()*100:.1f}% of hours)")
ax.axvline(-TAU, color="k", ls="--", lw=1)
ax.set_yscale("log")
ax.set_xlabel(r"$\Delta U = U_{102}-U_{41}$ (m/s)")
ax.set_ylabel("Number of hours (log)")
ax.legend(frameon=False, fontsize=10, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "hist_dU.pdf")

# ---- Figure B: monthly WNS frequency --------------------------------------
monthly = S.groupby(S.index.month).mean() * 100
fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.bar(monthly.index, monthly.values, color=C2)
ax.set_xticks(range(1, 13))
ax.set_xticklabels(list("JFMAMJJASOND"))
ax.set_ylabel(f"WNS hours (%), $\\tau={TAU}$ m/s")
ax.set_xlabel("Month (Jul 2024 – Jun 2026 pooled)")
ax.axhline(S.mean() * 100, color=C3, ls="--", lw=1, label="all-year mean")
ax.legend(frameon=False, fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "monthly_wns.pdf")

print("WNS fraction:", round(S.mean() * 100, 2))
print("Monthly %:\n", monthly.round(1).to_string())


# ---- Figure E/F: predictors vs dU, split into two 2x2 figures -------------
sensors = {
    "Ta": ("air_temperature", "air_temp_34m", "Air temperature (°C)"),
    "pa": ("air_pressure", "air_pressure_21m", "Air pressure (hPa)"),
    "RH": ("relative_humidity", "rel_humidity_34m", "Relative humidity (%)"),
    "Tw": ("sea_temperature", "sea_temp_T40_3m", "Sea temperature, 3 m (°C)"),
    "Hm0": ("wave", "Hm0", "Significant wave height (m)"),
    "Hmax": ("wave", "Hmax", "Maximum wave height (m)"),
    "Tp": ("wave", "Tp", "Peak wave period (s)"),
    "Tm02": ("wave", "Tm02", "Mean wave period (s)"),
}
pred = pd.DataFrame({k: load(f, n) for k, (f, n, _) in sensors.items()})
# Sea temperature at 3 m: fill the gaps of the T40 sensor with the NKE sensor at the same depth
pred["Tw"] = pred["Tw"].combine_first(load("sea_temperature", "sea_temp_NKE_3m"))
pred.loc[~pred["RH"].between(0, 100), "RH"] = np.nan
for c in ["Hm0", "Hmax", "Tp", "Tm02"]:
    pred.loc[pred[c] <= 0, c] = np.nan
pred.loc[pred["Hmax"] < pred["Hm0"], "Hmax"] = np.nan
df = pred.join(dU, how="inner")
df["S"] = (df["dU"] < -TAU).astype(float).where(df["dU"].notna())

for name, group in [("scatter_atmos", ["Ta", "pa", "RH", "Tw"]),
                    ("scatter_waves", ["Hm0", "Hmax", "Tp", "Tm02"])]:
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), sharey=True)
    for ax, X in zip(axes.flat, group):
        sub = df[[X, "dU", "S"]].dropna()
        x, y = sub[X].to_numpy(), sub["dU"].to_numpy()
        ax.hexbin(x, y, gridsize=45, mincnt=1, cmap="viridis", bins="log")
        ax.axhline(-TAU, color="white", ls="--", lw=1.4)
        ax.set_title(f"{X}:  r(ΔU) = {sub[X].corr(sub['dU']):.2f},   "
                     f"r(S) = {sub[X].corr(sub['S']):.2f}", fontsize=12)
        ax.set_xlabel(sensors[X][2])
        ax.grid(alpha=0.15)
    for ax in axes[:, 0]:
        ax.set_ylabel("ΔU (m/s)")
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=250)
