"""PlanktonWorld — honest genus-level niche explorer.

Click anywhere on the ocean, pick a month, and see which of 12 plankton
genera best match this location, month and environmental climatology in
the historical dataset. Presence-only OBIS data: scores are
relative suitability vs. the sampled background, never a probability of
presence, never real-time identification.

Run:  streamlit run app.py
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "model"))
from niche import NicheModel, OceanGrid, haversine_km  # noqa: E402

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
PRESETS = {
    "Dalian — Yellow Sea": (38.9, 121.6),
    "Jakarta — Java Sea": (-6.1, 106.9),
    "Baltic Sea": (58.5, 20.0),
    "South Pacific gyre": (-25.0, -140.0),
    "Custom point": None,
}
GENUS_GROUP = {
    "Aphanizomenon": "cyanobacterium",
    "Cerataulina": "diatom",
    "Chaetoceros": "diatom",
    "Dinophysis": "dinoflagellate",
    "Eutreptiella": "euglenoid flagellate",
    "Heterocapsa": "dinoflagellate",
    "Mesodinium": "ciliate",
    "Oocystis": "green alga",
    "Pseudosolenia": "diatom",
    "Pyramimonas": "green alga (prasinophyte)",
    "Skeletonema": "diatom",
    "Thalassiosira": "diatom",
}
ACCENT = "#2fd4b6"
INK = "#e9f2f2"
MUTED = "#8fb0b5"
PANEL = "#071c2b"
LINE = "#17384a"
MAX_ENV_CELL_KM = 500.0  # beyond this the nearest ocean cell is not "here"


# ---------------------------------------------------------------- data ----
@st.cache_data(show_spinner=False)
def load_data():
    occ = pd.read_csv(os.path.join(ROOT, "data", "app", "occurrences_slim.csv"))
    grid = pd.read_csv(os.path.join(ROOT, "data", "app", "ocean_grid_slim.csv"))
    return occ, grid


@st.cache_data(show_spinner=False)
def load_metrics():
    path = os.path.join(ROOT, "results", "metrics.json")
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    return None


@st.cache_resource(show_spinner="Fitting niche model on 28,914 OBIS records…")
def load_model():
    occ, _ = load_data()
    metrics = load_metrics()
    temperature = 1.0
    if metrics:
        temperature = metrics["temperature_calibration"]["best_temperature"]
    rows = [{
        "taxon": r.taxon, "lat": float(r.lat), "lon": float(r.lon),
        "month": int(r.month) if pd.notna(r.month) else None,
        "sst": float(r.sst) if pd.notna(r.sst) else None,
        "chl": float(r.chl) if pd.notna(r.chl) else None,
        "presence": 1,
    } for r in occ.itertuples(index=False)]
    return NicheModel(temperature=temperature).fit(rows)


@st.cache_resource(show_spinner=False)
def load_env_grid() -> OceanGrid:
    _, grid = load_data()
    return OceanGrid(grid.to_dict("records"))


def lookup_env(grid: pd.DataFrame, lat: float, lon: float, month: int) -> dict:
    """THE shared env rule (model.niche.OceanGrid.lookup): nearest monthly
    cell WITH SST within 500 km, chlorophyll from that same cell. Identical
    to training-data preparation and evaluation -- no train/serve skew."""
    return load_env_grid().lookup(lat, lon, month)


# ------------------------------------------------------------------ UI ----
CSS = """
<style>
.stApp { background: #03101c; color: #e9f2f2; }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; max-width: 1500px; }
h1.pw-title { font-size: clamp(3rem, 7vw, 6.2rem); font-weight: 200;
  letter-spacing: .14em; line-height: .95; margin: 0; color: #e9f2f2; }
h1.pw-title b { font-weight: 650; color: #2fd4b6; }
.pw-sub { color: #8fb0b5; font-size: 1.02rem; max-width: 62ch; margin: .7rem 0 0; }
.pw-caveat { border-left: 3px solid #e8c547; background: #071c2b;
  padding: .85rem 1.1rem; margin: 1.4rem 0 1.2rem; color: #d8e6e6;
  font-size: .95rem; line-height: 1.5; }
.pw-caveat b { color: #e8c547; }
.pw-label { color: #8fb0b5; font-size: .72rem; letter-spacing: .22em;
  text-transform: uppercase; margin-bottom: .35rem; }
.pw-big { font-size: 2.5rem; font-weight: 250; line-height: 1.05; }
.pw-big small { font-size: .95rem; color: #8fb0b5; }
.pw-panel { background: #071c2b; border: 1px solid #17384a;
  padding: 1rem 1.1rem; margin-bottom: 1rem; }
.pw-row { display: grid; grid-template-columns: 2rem 1fr auto; gap: .8rem;
  align-items: baseline; padding: .55rem 0; border-bottom: 1px solid #102c3e; }
.pw-rank { color: #8fb0b5; font-size: .85rem; }
.pw-genus { font-size: 1.12rem; }
.pw-genus i { font-style: italic; }
.pw-group { color: #8fb0b5; font-size: .82rem; margin-left: .5rem; }
.pw-meta { color: #8fb0b5; font-size: .8rem; margin-top: .15rem; }
.pw-share { font-size: 1.05rem; text-align: right; }
.pw-bar { height: 5px; background: #102c3e; margin-top: .4rem; }
.pw-bar > div { height: 5px; background: #2fd4b6; }
.pw-foot { color: #8fb0b5; font-size: .85rem; line-height: 1.6;
  border-top: 1px solid #17384a; margin-top: 2rem; padding-top: 1rem; }
div[data-testid="stNumberInput"] input, div[data-testid="stSelectbox"] > div > div {
  background: #071c2b; color: #e9f2f2; border-color: #17384a; border-radius: 2px; }
</style>
"""


def ranked_html(results: list[dict]) -> str:
    top_share = max(r["relative_share"] for r in results) or 1.0
    rows = []
    for i, r in enumerate(results, 1):
        width = 100.0 * r["relative_share"] / top_share
        opacity = 1.0 if i == 1 else max(0.35, 1.0 - 0.07 * i)
        ds = r["data_support"]
        rows.append(f"""
        <div class="pw-row">
          <div class="pw-rank">{i:02d}</div>
          <div>
            <span class="pw-genus"><i>{r['taxon']}</i></span>
            <span class="pw-group">{GENUS_GROUP.get(r['taxon'], '')}</span>
            <div class="pw-bar"><div style="width:{width:.1f}%;opacity:{opacity:.2f}"></div></div>
            <div class="pw-meta">data support <b>{ds['level']}</b> ·
              nearest record {r['nearest_occurrence_km']:,.0f} km ·
              {r['n_within_500km_selected_month']} records within 500 km in selected month ·
              peak month {MONTHS[r['seasonal']['peak_month'] - 1] if r['seasonal']['peak_month'] else '—'}</div>
          </div>
          <div class="pw-share">{r['relative_share'] * 100:.1f}%<br>
            <span class="pw-meta">ranking share</span></div>
        </div>""")
    return "".join(rows)


def build_map(grid, occ, lat, lon, month, layer, focus_taxon):
    """Equirectangular point map. Deliberately not Scattergeo: Plotly geo
    traces fetch topojson from a CDN at render time, which fails offline /
    behind some networks. Here the 2° ocean grid itself draws the world —
    land is where there are no ocean cells."""
    fig = go.Figure()
    cells = grid[grid["month"] == month]
    if layer in ("Sea-surface temperature", "Chlorophyll-a"):
        col = "sst" if layer == "Sea-surface temperature" else "chl"
        vals = cells[col]
        keep = vals.notna()
        z = vals[keep]
        if col == "chl":
            z = np.log10(z.clip(lower=0.01))
        fig.add_trace(go.Scattergl(
            x=cells.loc[keep, "lon"], y=cells.loc[keep, "lat"], mode="markers",
            marker=dict(size=5, color=z, colorscale=[[0, "#16456e"], [0.55, "#1b9e8c"], [1, "#e8c547"]],
                        cmin=-2 if col == "sst" else -2, cmax=30 if col == "sst" else 1,
                        colorbar=dict(title=dict(text="SST °C" if col == "sst" else "log₁₀ chl",
                                                 font=dict(color=MUTED)),
                                      tickfont=dict(color=MUTED),
                                      outlinewidth=0, thickness=10)),
            text=[f"{v:.2f}" for v in vals[keep]],
            hovertemplate="%{y:.0f}°, %{x:.0f}°<br>" +
                          ("SST %{text} °C" if col == "sst" else "chl %{text} mg/m³") +
                          "<extra>click to move here</extra>",
            name=layer))
    else:
        base = cells[cells["sst"].notna()]
        fig.add_trace(go.Scattergl(
            x=base["lon"], y=base["lat"], mode="markers",
            marker=dict(size=4, color="#12344d"), hoverinfo="skip",
            name="Ocean grid", showlegend=False))
        pts = occ[occ["taxon"] == focus_taxon]
        if len(pts) > 3000:
            pts = pts.sample(3000, random_state=0)
        fig.add_trace(go.Scattergl(
            x=pts["lon"], y=pts["lat"], mode="markers",
            marker=dict(size=4, color=ACCENT, opacity=0.6),
            hovertemplate=f"<i>{focus_taxon}</i> record<br>%{{y:.2f}}°, %{{x:.2f}}°<extra></extra>",
            name=f"{focus_taxon} records"))
    fig.add_trace(go.Scatter(
        x=[lon], y=[lat], mode="markers",
        marker=dict(size=16, symbol="diamond", color="#ffffff",
                    line=dict(color=ACCENT, width=2)),
        hovertemplate=f"query point<br>{lat:.2f}°, {lon:.2f}°<extra></extra>",
        name="Query point"))
    for gx in range(-150, 181, 30):
        fig.add_vline(x=gx, line=dict(color="#0e2a3d", width=1))
    for gy in range(-60, 86, 30):
        fig.add_hline(y=gy, line=dict(color="#0e2a3d", width=1))
    fig.update_layout(
        height=520, margin=dict(l=0, r=0, t=6, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#041826",
        font=dict(color=INK), legend=dict(orientation="h", y=1.04,
                                          font=dict(color=MUTED, size=11)),
        clickmode="event+select",
        xaxis=dict(range=[-182, 182], tickvals=list(range(-180, 181, 60)),
                   ticktext=[f"{abs(v)}°{'W' if v < 0 else 'E' if v else ''}"
                             for v in range(-180, 181, 60)],
                   gridcolor="#0e2a3d", zeroline=False, fixedrange=False),
        yaxis=dict(range=[-68, 88], tickvals=[-60, -30, 0, 30, 60],
                   ticktext=["60°S", "30°S", "0°", "30°N", "60°N"],
                   gridcolor="#0e2a3d", zeroline=False, scaleanchor="x",
                   scaleratio=1.35))
    return fig


def seasonal_fig(model, taxa, month):
    fig = go.Figure()
    colors = [ACCENT, "#e8c547", "#7fb3d5"]
    for taxon, color in zip(taxa, colors):
        counts = model.profiles[taxon].month_counts
        share = (counts + 1.0) / (counts.sum() + 12.0)
        fig.add_trace(go.Scatter(
            x=MONTHS, y=share * 100, mode="lines+markers", name=taxon,
            line=dict(color=color, width=2), marker=dict(size=5, color=color)))
    fig.add_vline(x=month - 1, line=dict(color="#ffffff", width=1, dash="dot"))
    fig.update_layout(
        height=240, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=MUTED, size=11),
        xaxis=dict(tickmode="array", tickvals=list(range(12)),
                   ticktext=[m[:3] for m in MONTHS], gridcolor="#0e2a3d"),
        yaxis=dict(title="% of dated records", gridcolor="#0e2a3d"),
        legend=dict(orientation="h", y=1.18, font=dict(size=11)))
    return fig


def main():
    st.set_page_config(page_title="PlanktonWorld — niche explorer",
                       page_icon="🌊", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    # Apply a pending map click before any widget is created.
    if "pending_point" in st.session_state:
        st.session_state["lat"], st.session_state["lon"] = \
            st.session_state.pop("pending_point")
        st.session_state["preset"] = "Custom point"
    st.session_state.setdefault("lat", PRESETS["Dalian — Yellow Sea"][0])
    st.session_state.setdefault("lon", PRESETS["Dalian — Yellow Sea"][1])
    st.session_state.setdefault("preset", "Dalian — Yellow Sea")
    st.session_state.setdefault("month", 7)

    occ, grid = load_data()
    model = load_model()
    metrics = load_metrics()

    st.markdown('<h1 class="pw-title">PLANKTON<b>WORLD</b></h1>',
                unsafe_allow_html=True)
    st.markdown(
        '<p class="pw-sub">Which of 12 plankton genera best match this '
        'location, month and environmental climatology in our historical '
        'dataset? 28,914 OBIS occurrence records · 12 genera · '
        '2013–2022 SST &amp; chlorophyll climatology.</p>',
        unsafe_allow_html=True)
    st.markdown(
        '<div class="pw-caveat"><b>Read this first.</b> This is a '
        'genus-level <b>environmental niche</b> model built on '
        '<b>presence-only</b> records. It is not real-time identification, '
        'not a bloom forecast, and the percentages are <b>ranking shares, '
        'not probabilities of presence</b>. Absence of records usually means '
        'nobody sampled there — OBIS is heavily biased toward coasts and '
        'monitoring stations. Data support is shown for every genus — a '
        'display heuristic, not calibrated uncertainty.</div>',
        unsafe_allow_html=True)

    def apply_preset():
        point = PRESETS[st.session_state["preset"]]
        if point:
            st.session_state["lat"], st.session_state["lon"] = point

    c1, c2, c3, c4 = st.columns([2.2, 1.2, 1.2, 2.4])
    with c1:
        st.selectbox("Preset location", list(PRESETS), key="preset",
                     on_change=apply_preset)
    with c2:
        st.number_input("Latitude", -85.0, 85.0, step=0.1, format="%.2f",
                        key="lat")
    with c3:
        st.number_input("Longitude", -180.0, 180.0, step=0.1, format="%.2f",
                        key="lon")
    with c4:
        st.slider("Month", 1, 12, key="month",
                  format="%d")
        st.caption(MONTHS[st.session_state["month"] - 1])

    lat = float(st.session_state["lat"])
    lon = float(st.session_state["lon"])
    month = int(st.session_state["month"])

    env = lookup_env(grid, lat, lon, month)
    pred = model.predict(lat, lon, month, env["sst"], env["chl"], top_k=0,
                         env_cell_dist_km=env["cell_dist_km"])
    results = pred["results"]
    top = results[0]

    left, right = st.columns([1.65, 1.0], gap="large")
    with left:
        layer = st.radio("Map layer",
                         ["Sea-surface temperature", "Chlorophyll-a",
                          "Records of top-ranked genus"],
                         horizontal=True, label_visibility="collapsed")
        focus = top["taxon"]
        fig = build_map(grid, occ, lat, lon, month, layer, focus)
        event = st.plotly_chart(fig, use_container_width=True,
                                on_select="rerun", key="world_map",
                                config={"displayModeBar": False})
        st.caption("Click an ocean cell to move the query point there. "
                   "Map shows the month's 2° climatology grid "
                   "(NOAA ERSSTv5 SST, NASA MODIS chlorophyll-a, 2013–2022).")
        try:
            points = event.selection.points if event else []
        except AttributeError:
            points = []
        if points:
            p = points[0]
            plat, plon = p.get("y"), p.get("x")
            if plat is not None and plon is not None and (
                    abs(plat - lat) > 0.01 or abs(plon - lon) > 0.01):
                st.session_state["pending_point"] = (float(plat), float(plon))
                st.rerun()

        st.markdown('<div class="pw-label">Seasonal signal — top 3 genera</div>',
                    unsafe_allow_html=True)
        st.plotly_chart(seasonal_fig(model, [r["taxon"] for r in results[:3]],
                                     month),
                        use_container_width=True,
                        config={"displayModeBar": False})
        st.caption("Global monthly distribution of sampled records "
                   "(smoothed share of each genus's dated records; not "
                   "local, hemisphere-mixed). Dotted line = selected month. "
                   "Sampling effort is seasonal too — treat peaks as hints.")

    with right:
        sst_txt = f"{env['sst']:.1f}<small> °C</small>" if env["sst"] is not None else "—"
        chl_txt = (f"{env['chl']:.2f}<small> mg/m³</small>"
                   if env["chl"] is not None else "—")
        env_note = (f"nearest ocean cell {env['cell_lat']:.0f}°, "
                    f"{env['cell_lon']:.0f}° · {env['cell_dist_km']:.0f} km away · "
                    f"{MONTHS[month - 1]} climatology")
        if not env["usable"]:
            env_note = (f"nearest ocean cell is {env['cell_dist_km']:.0f} km away — "
                        "too far to call these local conditions, so SST/chl "
                        "were not used. This point may be on land or ice.")
        st.markdown(f"""
        <div class="pw-panel">
          <div class="pw-label">Conditions here · {MONTHS[month - 1]}</div>
          <div style="display:flex;gap:2.2rem">
            <div><div class="pw-big">{sst_txt}</div><div class="pw-meta">sea-surface temp</div></div>
            <div><div class="pw-big">{chl_txt}</div><div class="pw-meta">chlorophyll-a (median)</div></div>
          </div>
          <div class="pw-meta" style="margin-top:.6rem">{env_note}</div>
          <div class="pw-meta">{pred['local_sampling']['records_within_500km_all_taxa']}
            thinned records (all genera) within 500 km ·
            spatial shrinkage {pred['local_sampling']['spatial_shrinkage']:.2f}</div>
        </div>""", unsafe_allow_html=True)

        st.markdown('<div class="pw-label">Ranked genera — relative niche '
                    'suitability</div>', unsafe_allow_html=True)
        st.markdown(ranked_html(results), unsafe_allow_html=True)

        comp = top["components"]
        st.markdown(f"""
        <div class="pw-panel" style="margin-top:1rem">
          <div class="pw-label">Why <i>{top['taxon']}</i> ranks first</div>
          <div class="pw-meta" style="font-size:.9rem;line-height:1.7">
            spatial log-ratio vs sampled background <b>{comp['spatial_log_ratio']:+.2f}</b><br>
            seasonal log-ratio <b>{comp['season_log_ratio']:+.2f}</b> ·
            environment log-ratio <b>{comp['env_log_ratio']:+.2f}</b>
            ({", ".join(comp['env_used']) or "no env input"})<br>
            kernel bandwidth {comp['bandwidth_km']:.0f} km ·
            {top['n_records']:,} thinned records ·
            nearest {top['nearest_occurrence_km']:,.0f} km
          </div>
        </div>""", unsafe_allow_html=True)

        ev_rows = "".join(
            f"<div class=\"pw-meta\" style=\"font-size:.9rem;line-height:1.7\">"
            f"<i>{r['taxon']}</i>: {r['n_within_500km_selected_month']} records "
            f"within 500 km in {MONTHS[month - 1]} · nearest record (any "
            f"month) {r['nearest_occurrence_km']:,.0f} km · data support "
            f"<b>{r['data_support']['level']}</b></div>"
            for r in results[:3])
        st.markdown(f"""
        <div class="pw-panel">
          <div class="pw-label">Directly observed evidence — top 3, {MONTHS[month - 1]}</div>
          {ev_rows}
          <div class="pw-meta">A genus can rank first on global seasonality /
          environment with zero nearby records in the selected month; this
          panel shows the local evidence separately. Env grid cell
          {env['cell_dist_km']:.0f} km away.</div>
        </div>""", unsafe_allow_html=True)

    if metrics:
        cv = metrics["spatial_block_cv"]
        foot_metrics = (
            f"Held-out spatial-block CV (10° blocks, 5 folds, thinned test, "
            f"200 km train buffer, {cv['n_ranked']:,} records ranked): "
            f"true genus in top 5 "
            f"{cv['top5'] * 100:.1f}% of the time (random "
            f"{cv['random_baseline']['top5'] * 100:.1f}%), top-1 "
            f"{cv['top1'] * 100:.1f}%, MRR {cv['mrr']:.3f}. Ranking shares "
            f"use development-selected temperature "
            f"T={metrics['temperature_calibration']['best_temperature']} "
            "(chosen on out-of-fold development data, not independently "
            "validated calibration). "
            "These are presence-only ranking metrics — not accuracy. "
            "Full detail in results/metrics.md.")
    else:
        foot_metrics = "Evaluation metrics not bundled with this deployment."
    st.markdown(f"""
    <div class="pw-foot">
      {foot_metrics}<br>
      Data: Ocean Biodiversity Information System (OBIS, obis.org) occurrence
      sample, 12 genera capped per latitude band — counts are not abundance.
      Full per-dataset attribution (433 source datasets, titles, citations,
      licenses): data/ATTRIBUTION.md in the repository. Code MIT; data is
      not MIT-licensed (see NOTICE).
      SST: NOAA ERSSTv5 via CoastWatch ERDDAP. Chlorophyll-a: NASA Aqua MODIS
      via ERDDAP. Both 2013–2022 monthly climatology, not current conditions.
      Method: per-genus spatial KDE ratio (shared 350 km bandwidth) vs pooled
      observation-density reference (moderates scores where sampling is
      sparse; does not correct relative ranking for effort) + global
      seasonal ratio + diagonal Gaussian SST/log-chl niche + weak
      retained-record-frequency prior, spatially thinned at 0.5°.
    </div>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
