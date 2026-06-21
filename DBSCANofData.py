import pandas as pd, numpy as np
from sklearn.cluster import DBSCAN

# --- load & clean ---
df = pd.read_csv('jan_to_may_police_violation_anonymized791b166.csv', low_memory=False)
df = df.dropna(subset=['latitude', 'longitude'])
# bounding box: drop stray/garbage coords outside greater Bengaluru
df = df[(df.latitude.between(12.7, 13.2)) & (df.longitude.between(77.3, 77.9))].copy()

# --- DBSCAN on haversine distance ---
# radians required because the haversine metric expects lat/lon in radians
coords = np.radians(df[['latitude', 'longitude']].values)

eps_km = 0.075                  # 75 m neighbourhood radius
eps = eps_km / 6371.0           # convert km -> radians (Earth radius 6371 km)

db = DBSCAN(
    eps=eps,
    min_samples=30,             # >=30 violations needed to seed a cluster
    metric='haversine',         # true great-circle distance, not flat Euclidean
    algorithm='ball_tree'       # ball_tree is the one that supports haversine
).fit(coords)

df['cluster'] = db.labels_      # integer cluster id; -1 = noise (unclustered)
clustered = df[df.cluster != -1].copy()

print('clusters:', clustered.cluster.nunique())
print('clustered points:', len(clustered))
print('noise points:', (df.cluster == -1).sum())