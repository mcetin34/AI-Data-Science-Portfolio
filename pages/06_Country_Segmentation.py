from pathlib import Path
import joblib
import pandas as pd
import plotly.express as px
import sklearn
import streamlit as st
from sklearn.metrics import silhouette_score

st.set_page_config(page_title='Country Segmentation', layout='wide')
st.title('Country Segmentation')
st.caption('Clustering | KMeans | Socioeconomic Analysis')
st.write('Explore country groups based on nine socioeconomic indicators.')
root = Path(__file__).resolve().parents[1]
data_path = root / 'data' / 'country_clusters.csv'
model_path = root / 'models' / 'country_segmentation_model.pkl'
features = ['child_mort', 'exports', 'health', 'imports', 'income', 'inflation', 'life_expec', 'total_fer', 'gdpp']
labels = {0: 'Moderate income', 1: 'Lower income and health indicators', 2: 'High international trade', 3: 'Higher income and health indicators', 4: 'High inflation outlier'}
colors = {'0': '#E41A1C', '1': '#377EB8', '2': '#4DAF4A', '3': '#984EA3', '4': '#FF7F00'}
country_codes = {'Afghanistan': 'AFG',
 'Albania': 'ALB',
 'Algeria': 'DZA',
 'Angola': 'AGO',
 'Antigua and Barbuda': 'ATG',
 'Argentina': 'ARG',
 'Armenia': 'ARM',
 'Australia': 'AUS',
 'Austria': 'AUT',
 'Azerbaijan': 'AZE',
 'Bahamas': 'BHS',
 'Bahrain': 'BHR',
 'Bangladesh': 'BGD',
 'Barbados': 'BRB',
 'Belarus': 'BLR',
 'Belgium': 'BEL',
 'Belize': 'BLZ',
 'Benin': 'BEN',
 'Bhutan': 'BTN',
 'Bolivia': 'BOL',
 'Bosnia and Herzegovina': 'BIH',
 'Botswana': 'BWA',
 'Brazil': 'BRA',
 'Brunei': 'BRN',
 'Bulgaria': 'BGR',
 'Burkina Faso': 'BFA',
 'Burundi': 'BDI',
 'Cambodia': 'KHM',
 'Cameroon': 'CMR',
 'Canada': 'CAN',
 'Cape Verde': 'CPV',
 'Central African Republic': 'CAF',
 'Chad': 'TCD',
 'Chile': 'CHL',
 'China': 'CHN',
 'Colombia': 'COL',
 'Comoros': 'COM',
 'Congo, Dem. Rep.': 'COD',
 'Congo, Rep.': 'COG',
 'Costa Rica': 'CRI',
 "Cote d'Ivoire": 'CIV',
 'Croatia': 'HRV',
 'Cyprus': 'CYP',
 'Czech Republic': 'CZE',
 'Denmark': 'DNK',
 'Dominican Republic': 'DOM',
 'Ecuador': 'ECU',
 'Egypt': 'EGY',
 'El Salvador': 'SLV',
 'Equatorial Guinea': 'GNQ',
 'Eritrea': 'ERI',
 'Estonia': 'EST',
 'Fiji': 'FJI',
 'Finland': 'FIN',
 'France': 'FRA',
 'Gabon': 'GAB',
 'Gambia': 'GMB',
 'Georgia': 'GEO',
 'Germany': 'DEU',
 'Ghana': 'GHA',
 'Greece': 'GRC',
 'Grenada': 'GRD',
 'Guatemala': 'GTM',
 'Guinea': 'GIN',
 'Guinea-Bissau': 'GNB',
 'Guyana': 'GUY',
 'Haiti': 'HTI',
 'Hungary': 'HUN',
 'Iceland': 'ISL',
 'India': 'IND',
 'Indonesia': 'IDN',
 'Iran': 'IRN',
 'Iraq': 'IRQ',
 'Ireland': 'IRL',
 'Israel': 'ISR',
 'Italy': 'ITA',
 'Jamaica': 'JAM',
 'Japan': 'JPN',
 'Jordan': 'JOR',
 'Kazakhstan': 'KAZ',
 'Kenya': 'KEN',
 'Kiribati': 'KIR',
 'Kuwait': 'KWT',
 'Kyrgyz Republic': 'KGZ',
 'Lao': 'LAO',
 'Latvia': 'LVA',
 'Lebanon': 'LBN',
 'Lesotho': 'LSO',
 'Liberia': 'LBR',
 'Libya': 'LBY',
 'Lithuania': 'LTU',
 'Luxembourg': 'LUX',
 'Macedonia, FYR': 'MKD',
 'Madagascar': 'MDG',
 'Malawi': 'MWI',
 'Malaysia': 'MYS',
 'Maldives': 'MDV',
 'Mali': 'MLI',
 'Malta': 'MLT',
 'Mauritania': 'MRT',
 'Mauritius': 'MUS',
 'Micronesia, Fed. Sts.': 'FSM',
 'Moldova': 'MDA',
 'Mongolia': 'MNG',
 'Montenegro': 'MNE',
 'Morocco': 'MAR',
 'Mozambique': 'MOZ',
 'Myanmar': 'MMR',
 'Namibia': 'NAM',
 'Nepal': 'NPL',
 'Netherlands': 'NLD',
 'New Zealand': 'NZL',
 'Niger': 'NER',
 'Nigeria': 'NGA',
 'Norway': 'NOR',
 'Oman': 'OMN',
 'Pakistan': 'PAK',
 'Panama': 'PAN',
 'Paraguay': 'PRY',
 'Peru': 'PER',
 'Philippines': 'PHL',
 'Poland': 'POL',
 'Portugal': 'PRT',
 'Qatar': 'QAT',
 'Romania': 'ROU',
 'Russia': 'RUS',
 'Rwanda': 'RWA',
 'Samoa': 'WSM',
 'Saudi Arabia': 'SAU',
 'Senegal': 'SEN',
 'Serbia': 'SRB',
 'Seychelles': 'SYC',
 'Sierra Leone': 'SLE',
 'Singapore': 'SGP',
 'Slovak Republic': 'SVK',
 'Slovenia': 'SVN',
 'Solomon Islands': 'SLB',
 'South Africa': 'ZAF',
 'South Korea': 'KOR',
 'Spain': 'ESP',
 'Sri Lanka': 'LKA',
 'St. Vincent and the Grenadines': 'VCT',
 'Sudan': 'SDN',
 'Suriname': 'SUR',
 'Sweden': 'SWE',
 'Switzerland': 'CHE',
 'Tajikistan': 'TJK',
 'Tanzania': 'TZA',
 'Thailand': 'THA',
 'Timor-Leste': 'TLS',
 'Togo': 'TGO',
 'Tonga': 'TON',
 'Tunisia': 'TUN',
 'Turkey': 'TUR',
 'Turkmenistan': 'TKM',
 'Uganda': 'UGA',
 'Ukraine': 'UKR',
 'United Arab Emirates': 'ARE',
 'United Kingdom': 'GBR',
 'United States': 'USA',
 'Uruguay': 'URY',
 'Uzbekistan': 'UZB',
 'Vanuatu': 'VUT',
 'Venezuela': 'VEN',
 'Vietnam': 'VNM',
 'Yemen': 'YEM',
 'Zambia': 'ZMB'}

@st.cache_data
def load_data(path, modified_time):
    return pd.read_csv(path)

@st.cache_resource
def load_model(path, modified_time):
    return joblib.load(path)

if not data_path.is_file():
    st.warning('Add country_clusters.csv to the data folder.')
    st.stop()
try:
    df = load_data(data_path, data_path.stat().st_mtime_ns)
    if not set(['country', 'Cluster'] + features).issubset(df.columns):
        raise ValueError('Missing required columns in CSV.')
    df['Cluster'] = df['Cluster'].astype(int)
    if not set(df['Cluster']).issubset(labels):
        raise ValueError('Unexpected cluster labels.')
    if df[features].isna().any().any():
        raise ValueError('Missing feature values.')
except Exception as error:
    st.error(f'Data could not be loaded: {error}')
    st.stop()

a, b, c, d = st.columns(4)
a.metric('Countries', len(df))
b.metric('Features', len(features))
c.metric('Clusters', df['Cluster'].nunique())
d.metric('Silhouette Score (notebook)', '≈ 0.30')
st.info('Historical educational dataset. Cluster descriptions are relative to this dataset, not official country classifications or current economic conditions. Cluster separation is limited; two clusters contain very few countries.')

st.subheader('World map')
selected = st.multiselect('Show clusters', sorted(df['Cluster'].unique().tolist()), default=sorted(df['Cluster'].unique().tolist()))
view = df[df['Cluster'].isin(selected)].copy()
view['ISO3'] = view['country'].map(country_codes)
view['Cluster label'] = view['Cluster'].astype(str)
if view['ISO3'].isna().any():
    st.warning('Some country names could not be mapped: ' + ', '.join(view.loc[view['ISO3'].isna(), 'country']))
fig = px.choropleth(view, locations='ISO3', color='Cluster label', hover_name='country',
                    hover_data={'ISO3': False, 'income': ':,.0f', 'life_expec': ':.1f'},
                    color_discrete_map=colors, category_orders={'Cluster label': list(colors)}, projection='natural earth')
fig.update_layout(margin=dict(l=0,r=0,t=0,b=0), legend_title_text='Cluster', height=450)
st.plotly_chart(fig, use_container_width=True)
st.caption('Countries with small geographic areas may be hard to see on the map; all records are available in the table.')

st.subheader('Cluster profiles')
summary = df.groupby('Cluster')[features].mean().round(2)
summary.insert(0, 'Countries', df.groupby('Cluster').size())
summary.insert(1, 'Description', summary.index.map(labels))
st.dataframe(summary, use_container_width=True)
st.bar_chart(df['Cluster'].value_counts().sort_index())
fig = px.scatter(view, x='income', y='life_expec', color='Cluster label', hover_name='country', color_discrete_map=colors, category_orders={'Cluster label': list(colors)}, labels={'income': 'Net income per person', 'life_expec': 'Life expectancy (years)'})
st.plotly_chart(fig, use_container_width=True)
st.subheader('Country explorer')
country = st.selectbox('Select country', sorted(df['country']), index=sorted(df['country']).index('Turkey') if 'Turkey' in df['country'].values else 0)
row = df[df['country'] == country].iloc[0]
st.metric('Recorded cluster', int(row['Cluster']))
st.caption(labels[int(row['Cluster'])])
st.dataframe(pd.DataFrame({'Country': row[features].astype(float), 'Cluster average': summary.loc[int(row['Cluster']), features].astype(float)}))
st.dataframe(view[['country', 'Cluster'] + features], hide_index=True, use_container_width=True)

st.subheader('Country scenario simulator')
if not model_path.is_file():
    st.warning('Add country_segmentation_model.pkl to the models folder to enable predictions.')
    st.stop()
if sklearn.__version__ != '1.6.1':
    st.error(f'Expected scikit-learn 1.6.1; installed: {sklearn.__version__}.')
    st.stop()
try:
    model = load_model(model_path, model_path.stat().st_mtime_ns)
    if list(model.feature_names_in_) != features:
        raise ValueError('Model feature names do not match the notebook.')
    if not (model.predict(df[features]) == df['Cluster'].to_numpy()).all():
        raise ValueError('The saved model and CSV cluster labels do not match. Use files from the same notebook run.')
except Exception as error:
    st.error(f'Model validation failed: {error}')
    st.stop()
cols = st.columns(3)
values = {}
for i, feature in enumerate(features):
    with cols[i % 3]:
        values[feature] = st.number_input(feature, min_value=float(df[feature].min()), max_value=float(df[feature].max()), value=float(row[feature]), key=f'{country}_{feature}', format='%.3f')
try:
    prediction = int(model.predict(pd.DataFrame([values], columns=features))[0])
    st.metric('Predicted cluster', prediction)
    st.write(labels[prediction])
    st.caption('Hypothetical scenario within observed feature ranges. StandardScaler is applied automatically by the saved pipeline.')
except Exception as error:
    st.error(f'Prediction failed: {error}')
st.caption('Dataset: https://www.kaggle.com/datasets/rohan0301/unsupervised-learning-on-country-data')
