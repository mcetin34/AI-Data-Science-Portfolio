from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sklearn
import streamlit as st

st.set_page_config(page_title='Geospatial Clustering', page_icon='📍', layout='wide')
st.title('Geospatial Clustering | Logistics Analytics')
st.caption('KMeans clustering of delivery locations in India')
root = Path(__file__).resolve().parent.parent
features = ['Latitude', 'Longitude']
model_path = root / 'models' / 'geospatial_clustering_model.pkl'
data_path = root / 'data' / 'delivery_clusters.csv'

@st.cache_resource
def load_model(path, modified):
    return joblib.load(path)

@st.cache_data
def load_data(path, modified):
    return pd.read_csv(path)

if sklearn.__version__ != '1.6.1':
    st.error(f'Training version: scikit-learn 1.6.1. Installed: {sklearn.__version__}. Match the versions first.')
    st.stop()
if not model_path.exists() or not data_path.exists():
    st.error('Add geospatial_clustering_model.pkl to models/ and delivery_clusters.csv to data/.')
    st.stop()
try:
    km = load_model(model_path, model_path.stat().st_mtime_ns)
    df = load_data(data_path, data_path.stat().st_mtime_ns)
    df = df[features + ['Cluster']].copy()
    if df.empty or not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError('Empty or invalid coordinate data.')
    if not (df.Latitude.between(8, 38).all() and df.Longitude.between(68, 98).all()):
        raise ValueError('Coordinates outside the notebook filter.')
    if km.n_clusters != 20 or list(km.feature_names_in_) != features:
        raise ValueError('Unexpected model features or cluster count.')
    if not np.array_equal(km.predict(df[features]), df['Cluster'].to_numpy()):
        raise ValueError('CSV cluster labels do not match the saved model.')
except Exception as exc:
    st.error(f'Unable to load matching model and data: {exc}')
    st.stop()

centers = pd.DataFrame(km.cluster_centers_, columns=features)
centers['Cluster'] = centers.index
counts = df['Cluster'].value_counts().sort_index()
a, b, c = st.columns(3)
a.metric('Delivery records', f'{len(df):,}')
b.metric('Clusters', km.n_clusters)
c.metric('Notebook Silhouette Score', '≈ 0.92')
st.caption('Silhouette Score was calculated on a sample of 5,000 records. Twenty was the best tested cluster count, not a proven optimum.')

st.subheader('Delivery regions')
selected = st.multiselect('Filter clusters (empty = all)', options=centers.Cluster.tolist())
visible = df[df.Cluster.isin(selected)] if selected else df
visible_centers = centers[centers.Cluster.isin(selected)] if selected else centers
# Limit map markers for responsive display; statistics use all records.
points = visible.sample(n=min(10000, len(visible)), random_state=42).copy()
points['Region'] = points.Cluster.astype(str)
colors = {str(i): color for i, color in enumerate(px.colors.qualitative.Light24[:20])}
fig = px.scatter_geo(points, lat='Latitude', lon='Longitude', color='Region',
                     color_discrete_map=colors, scope='asia', opacity=0.55)
fig.add_trace(go.Scattergeo(lat=visible_centers.Latitude, lon=visible_centers.Longitude,
                            mode='markers', name='Cluster centers',
                            text=visible_centers.Cluster.astype(str),
                            marker=dict(size=11, color='black', symbol='x'),
                            hovertemplate='Cluster %{text}<br>%{lat:.4f}, %{lon:.4f}<extra></extra>'))
fig.update_geos(fitbounds='locations', showcountries=True)
fig.update_layout(height=550, margin=dict(l=0,r=0,t=10,b=0))
st.plotly_chart(fig, use_container_width=True)
st.caption(f'Map displays {len(points):,} of {len(visible):,} selected delivery records and all selected centers.')
st.subheader('Cluster distribution')
st.bar_chart(counts.rename('Deliveries'))
summary = centers.join(counts.rename('Deliveries'), on='Cluster')
st.dataframe(summary, use_container_width=True, hide_index=True)

st.subheader('New delivery location simulator')
a, b = st.columns(2)
lat = a.number_input('Latitude', min_value=8.0, max_value=38.0, value=19.0760, format='%.6f')
lon = b.number_input('Longitude', min_value=68.0, max_value=98.0, value=72.8777, format='%.6f')
sample = pd.DataFrame([[lat, lon]], columns=features)
cluster = int(km.predict(sample)[0])
center = centers.loc[cluster]
a, b = st.columns(2)
a.metric('Predicted cluster', cluster)
b.metric('Existing deliveries in cluster', int(counts.get(cluster, 0)))
st.write(f'Cluster center: {center.Latitude:.6f}, {center.Longitude:.6f}')
st.caption('The rectangular input bounds do not verify national borders or actual service coverage. A nearest cluster is always assigned, even for distant locations.')
st.info('Educational demonstration: raw latitude/longitude Euclidean distance is approximate. Cluster centers are not optimal warehouse sites; road distances, traffic and capacity are not modeled.')
