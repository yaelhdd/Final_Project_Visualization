#!/usr/bin/env python3
"""
Interactive Choropleth – Multi-Metric + Year Selector
Exports a standalone HTML file with dropdown controls and play animation.
"""

import pandas as pd
import pycountry
import plotly.graph_objects as go
import json

# ── Load & Clean ──────────────────────────────────────────────────────
df = pd.read_csv('data/protests_nlp.csv')

# ── Country name → ISO-3 mapping ─────────────────────────────────────
_NAME_FIXES = {
    'South Korea': 'Korea, Republic of',
    'North Korea': "Korea, Democratic People's Republic of",
    'Russia': 'Russian Federation',
    'Iran': 'Iran, Islamic Republic of',
    'Venezuela': 'Venezuela, Bolivarian Republic of',
    'Bolivia': 'Bolivia, Plurinational State of',
    'Tanzania': 'Tanzania, United Republic of',
    'Syria': 'Syrian Arab Republic',
    'Vietnam': 'Viet Nam',
    'Moldova': 'Moldova, Republic of',
    'Laos': "Lao People's Democratic Republic",
    'Taiwan': 'Taiwan, Province of China',
    'Palestine': 'Palestine, State of',
    'Ivory Coast': "Côte d'Ivoire",
    'Czech Republic': 'Czechia',
    'Eswatini': 'Eswatini',
    'DR Congo': 'Congo, The Democratic Republic of the',
    'Republic of the Congo': 'Congo',
    'Kyrgyzstan': 'Kyrgyzstan',
    'Cape Verde': 'Cabo Verde',
    'Turkey': 'Türkiye',
    'Democratic Republic of the Congo': 'Congo, The Democratic Republic of the',
    'Kosovo': 'XKX',          # handled below
    'Gaza Strip': 'PSE',      # handled below
    'West Bank': 'PSE',       # handled below
}

# Direct ISO-3 overrides for entities without standard pycountry entries
_ISO3_OVERRIDES = {
    'Kosovo': 'XKX',
    'Gaza Strip': 'PSE',
    'West Bank': 'PSE',
}

def country_to_iso3(name):
    if name in _ISO3_OVERRIDES:
        return _ISO3_OVERRIDES[name]
    lookup = _NAME_FIXES.get(name, name)
    try:
        return pycountry.countries.lookup(lookup).alpha_3
    except LookupError:
        return None

df['iso3'] = df['Country'].map(country_to_iso3)

BOOL_COLS = [
    'Violent government response',
    'Protests with a significant outcome',
]
for c in BOOL_COLS:
    if df[c].dtype == object:
        df[c] = df[c].map({'True': True, 'False': False, True: True, False: False})

# ── Numeric columns for size & duration ───────────────────────────────
df['Size_numeric'] = pd.to_numeric(df['Size_numeric'], errors='coerce')
df['Duration_days'] = pd.to_numeric(df['Duration_days'], errors='coerce')

# Remove duration outliers (> 1000 days) for avg duration calc only
DURATION_OUTLIER_THRESHOLD = 1000
duration_outliers = df[df['Duration_days'] > DURATION_OUTLIER_THRESHOLD][['Country', 'Duration_days']].copy()
n_outliers = len(duration_outliers)
df['Duration_capped'] = df['Duration_days'].where(
    df['Duration_days'] <= DURATION_OUTLIER_THRESHOLD
)

# Drop rows with no ISO-3 mapping (rare edge cases)
unmapped = df[df['iso3'].isna()]['Country'].unique()
if len(unmapped):
    print(f"  ⚠ Unmapped countries (skipped): {', '.join(unmapped)}")
df = df.dropna(subset=['iso3'])

# ── Aggregate by Country + Year ───────────────────────────────────────
agg = (
    df.groupby(['Country', 'iso3', 'Year'])
    .agg(
        protest_count=('Country', 'size'),
        violence_pct=('Violent government response', 'mean'),
        outcome_pct=('Protests with a significant outcome', 'mean'),
        avg_size=('Size_numeric', 'mean'),
        avg_duration=('Duration_capped', 'mean'),
    )
    .reset_index()
)

for col in ['violence_pct', 'outcome_pct']:
    agg[col] = (agg[col] * 100).round(1)
agg['avg_size'] = agg['avg_size'].round(0)
agg['avg_duration'] = agg['avg_duration'].round(1)

years = sorted(agg['Year'].unique())

# Explicit Peach colorscale as [[position, color], ...] so it works in
# both Python-side Plotly AND browser-side Plotly.js restyle calls.
PEACH_SCALE = [
    [0.0,   'rgb(253,224,197)'],
    [0.167, 'rgb(250,203,166)'],
    [0.333, 'rgb(248,181,139)'],
    [0.5,   'rgb(245,158,114)'],
    [0.667, 'rgb(242,133,93)'],
    [0.833, 'rgb(239,106,76)'],
    [1.0,   'rgb(235,74,64)'],
]

METRICS = {
    'Protest Count':                {'col': 'protest_count', 'agg': 'sum'},
    'Violent Response Rate (%)':    {'col': 'violence_pct',  'agg': 'mean'},
    'Significant Outcome Rate (%)': {'col': 'outcome_pct',   'agg': 'mean'},
    'Avg. Protest Size':            {'col': 'avg_size',      'agg': 'mean'},
    'Avg. Protest Duration (days)': {'col': 'avg_duration',  'agg': 'mean'},
}

# Build disclaimer text for duration metric
_outlier_lines = ', '.join(
    f"{row['Country']} ({int(row['Duration_days'])}d)"
    for _, row in duration_outliers.iterrows()
)
DURATION_DISCLAIMER = (
    f"* {n_outliers} protest(s) with duration exceeding "
    f"{DURATION_OUTLIER_THRESHOLD} days excluded from averages: {_outlier_lines}."
)

# ── Pre-compute every (metric, year) slice ────────────────────────────
all_data = {}
for mname, cfg in METRICS.items():
    all_data[mname] = {}

    # "All years" aggregate
    if cfg['agg'] == 'sum':
        d = agg.groupby(['Country', 'iso3'])[cfg['col']].sum().reset_index()
    else:
        d = agg.groupby(['Country', 'iso3'])[cfg['col']].mean().round(1).reset_index()
    all_data[mname]['All'] = {
        'iso3': d['iso3'].tolist(),
        'names': d['Country'].tolist(),
        'values': d[cfg['col']].tolist(),
    }

    # Per year
    for y in years:
        dy = agg[agg['Year'] == y]
        all_data[mname][str(y)] = {
            'iso3': dy['iso3'].tolist(),
            'names': dy['Country'].tolist(),
            'values': dy[cfg['col']].tolist(),
        }

# ── Initial Plotly figure ─────────────────────────────────────────────
init_metric = 'Protest Count'
init_cfg = METRICS[init_metric]
init_d = all_data[init_metric]['All']

fig = go.Figure(go.Choropleth(
    locations=init_d['iso3'],
    locationmode='ISO-3',
    z=init_d['values'],
    text=init_d['names'],
    colorscale=PEACH_SCALE,
    colorbar=dict(title=init_metric),
    hovertemplate='%{text}<br>' + init_metric + ': %{z}<extra></extra>',
))
fig.update_layout(
    geo=dict(showframe=False, showcoastlines=True, projection_type='natural earth'),
    title=dict(text=f'{init_metric} by Country (2016–2024)', x=0.5),
    margin=dict(l=0, r=0, t=60, b=0),
    height=550,
)

plot_div = fig.to_html(include_plotlyjs=False, full_html=False, div_id='choropleth')

# ── Assemble standalone HTML ──────────────────────────────────────────
metric_options = ''.join(f'<option value="{m}">{m}</option>' for m in METRICS)
year_options   = ''.join(f'<option value="{y}">{y}</option>' for y in years)

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Interactive Protest Choropleth</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      margin: 0; padding: 24px;
      background: #f5f6fa;
      color: #333;
    }}
    h1 {{
      text-align: center; margin: 0 0 4px;
      font-size: 1.6rem; color: #222;
    }}
    .subtitle {{
      text-align: center; color: #777; font-size: 0.85rem; margin-bottom: 16px;
    }}
    .controls {{
      display: flex; justify-content: center; gap: 28px;
      flex-wrap: wrap; margin-bottom: 14px;
    }}
    .control-group {{
      display: flex; align-items: center; gap: 8px;
    }}
    .control-group label {{
      font-weight: 600; color: #555; font-size: 14px;
    }}
    select {{
      padding: 8px 12px; border: 1px solid #ccc; border-radius: 6px;
      font-size: 14px; background: #fff; cursor: pointer; min-width: 220px;
    }}
    select:hover {{ border-color: #888; }}
    #chart-box {{
      background: #fff; border-radius: 10px;
      box-shadow: 0 2px 10px rgba(0,0,0,0.07); padding: 8px 10px;
    }}
    .play-bar {{
      display: flex; justify-content: center; align-items: center;
      gap: 12px; margin-top: 12px;
    }}
    button {{
      padding: 7px 22px; border: 1px solid #bbb; border-radius: 6px;
      font-size: 13px; background: #fff; cursor: pointer; transition: .15s;
    }}
    button:hover {{ background: #eee; }}
    button.active {{ background: #ddd; border-color: #888; }}
    .speed-label {{ font-size: 12px; color: #888; }}
    .disclaimer {{
      text-align: center; color: #999; font-size: 0.78rem;
      font-style: italic; margin-top: 8px; min-height: 1.2em;
    }}
  </style>
</head>
<body>
  <h1>Protests In Number Around The World </h1>
  <p class="subtitle">Where and when is it common to take the streets? \n How does the government take it?  Play to animate through the timeline.</p>

  <div class="controls">
    <div class="control-group">
      <label for="metric-sel">Metric:</label>
      <select id="metric-sel">{metric_options}</select>
    </div>
    <div class="control-group">
      <label for="year-sel">Year:</label>
      <select id="year-sel">
        <option value="All" selected>All Years</option>
        {year_options}
      </select>
    </div>
  </div>

  <div id="chart-box">{plot_div}</div>

  <div class="play-bar">
    <button id="play-btn" onclick="togglePlay()">&#9654;&ensp;Play</button>
    <span class="speed-label" id="speed-lbl">1.5 s / step</span>
  </div>
  <p class="disclaimer" id="disclaimer"></p>

<script>
// ── data ──
var DATA    = {json.dumps(all_data)};
var YEARS   = {json.dumps([str(y) for y in years])};
var PEACH   = {json.dumps(PEACH_SCALE)};

var DURATION_DISCLAIMER = {json.dumps(DURATION_DISCLAIMER)};
var DURATION_KEY = 'Avg. Protest Duration (days)';

var metricSel   = document.getElementById('metric-sel');
var yearSel     = document.getElementById('year-sel');
var playBtn     = document.getElementById('play-btn');
var disclaimEl  = document.getElementById('disclaimer');
var playing = false, timer = null;

function refresh() {{
  var m   = metricSel.value;
  var y   = yearSel.value;
  var d   = DATA[m][y];
  var lbl = y === 'All' ? '2016\\u20132024' : y;

  Plotly.restyle('choropleth', {{
    locations:    [d.iso3],
    z:            [d.values],
    text:         [d.names],
    colorscale:   [PEACH],
    'colorbar.title': m,
    hovertemplate: '%{{text}}<br>' + m + ': %{{z}}<extra></extra>'
  }});
  Plotly.relayout('choropleth', {{
    'title.text': m + ' by Country (' + lbl + ')'
  }});

  disclaimEl.textContent = (m === DURATION_KEY) ? DURATION_DISCLAIMER : '';
}}

metricSel.addEventListener('change', refresh);
yearSel.addEventListener('change', function() {{ stopPlay(); refresh(); }});

function togglePlay() {{ playing ? stopPlay() : startPlay(); }}

function startPlay() {{
  playing = true;
  playBtn.innerHTML = '&#9646;&#9646;&ensp;Pause';
  playBtn.classList.add('active');
  var seq = ['All'].concat(YEARS);
  var idx = seq.indexOf(yearSel.value);
  timer = setInterval(function() {{
    idx = (idx + 1) % seq.length;
    yearSel.value = seq[idx];
    refresh();
  }}, 1200);
}}

function stopPlay() {{
  playing = false;
  playBtn.innerHTML = '&#9654;&ensp;Play';
  playBtn.classList.remove('active');
  clearInterval(timer); timer = null;
}}
</script>
</body>
</html>"""

out = 'choropleth_interactive.html'
with open(out, 'w') as f:
    f.write(html)

print(f"✔ Exported → {out}")
