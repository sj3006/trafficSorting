import pandas as pd, numpy as np
import folium
from folium.plugins import HeatMap

# --- load the raw violations (same clean/bounding-box as the DBSCAN step) ---
df = pd.read_csv('/mnt/user-data/uploads/jan_to_may_police_violation_anonymized791b166.csv',
                 low_memory=False)
df = df.dropna(subset=['latitude', 'longitude'])
df = df[(df.latitude.between(12.7, 13.2)) & (df.longitude.between(77.3, 77.9))]

# ranked hotspots produced by the DBSCAN + EPI step
agg = pd.read_csv('hotspots_ranked.csv', index_col=0)

# --- base map centered on Bengaluru ---
m = folium.Map(location=[12.97, 77.59], zoom_start=12, tiles='cartodbpositron')

# --- density heatmap layer: every violation as a weighted point ---
HeatMap(
    df[['latitude', 'longitude']].values.tolist(),
    radius=8,        # influence radius of each point (px)
    blur=10,         # smoothing between points
    min_opacity=0.3  # faintest visible density
).add_to(m)

# --- top-25 hotspot markers, clickable with EPI stats ---
for rank, row in agg.head(25).iterrows():
    folium.CircleMarker(
        [row['lat'], row['lon']],
        radius=6, color='#c1121f', fill=True, fill_opacity=0.9,
        popup=folium.Popup(
            f"<b>#{rank} EPI {row['EPI']:.1f}</b><br>"
            f"{row['station']}<br>"
            f"{int(row['violations'])} violations<br>"
            f"impact {row['avg_impact_w']:.2f}<br>"
            f"{row['recur_days']} active days",
            max_width=260)
    ).add_to(m)

# --- write the standalone interactive HTML ---
m.save('/mnt/user-data/outputs/parking_hotspot_heatmap.html')