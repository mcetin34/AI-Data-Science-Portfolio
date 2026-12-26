import streamlit as st

st.set_page_config(page_title='Applied AI & Data Science Studio', page_icon='📊', layout='wide')
st.title('Applied AI & Data Science Studio')
st.caption('Murat Çetin | Applied machine learning portfolio')
st.write('A portfolio of business-oriented data science projects, developed incrementally.')
a, b, c = st.columns(3)
a.metric('Available projects', '21 / 21')
b.metric('Categories', 10)
c.metric('Available models', 17)

categories = {'Regression': 3, 'Classification': 2, 'Clustering': 2,
              'Computer Vision': 2, 'Natural Language Processing': 2,
              'Recommendation Systems': 2, 'Time Series': 2,
              'Data Visualization': 2, 'AI Agents': 2, 'Deep Learning': 2}
columns = st.columns(2)
for i, (category, total) in enumerate(categories.items()):
    with columns[i % 2]:
        with st.container(border=True):
            st.subheader(category)
            if category == 'Regression':
                st.caption(f'3 / {total} projects available')
                st.page_link('pages/01_Product_Demand.py', label='Product Demand Prediction', icon='📈')
                st.page_link('pages/02_Delivery_Time.py', label='Food Delivery Time Prediction', icon='🚚')
                st.page_link('pages/03_Advertising_Sales.py', label='Advertising Sales Prediction', icon='📢')
            elif category == 'Classification':
                st.caption(f'2 / {total} projects available')
                st.page_link('pages/04_Customer_Churn.py', label='Customer Churn Prediction', icon='👥')
                st.page_link('pages/05_Predictive_Maintenance.py', label='Predictive Maintenance', icon='⚙️')
            elif category == 'Clustering':
                st.caption(f'2 / {total} projects available')
                st.page_link('pages/06_Country_Segmentation.py', label='Country Segmentation', icon='🌍')
                st.page_link('pages/07_Geospatial_Clustering.py', label='Geospatial Clustering', icon='📍')
            elif category == 'Computer Vision':
                st.caption(f'2 / {total} projects available')
                st.page_link('pages/08_Object_Counting.py', label='Object Counting with YOLO', icon='📷')
                st.page_link('pages/09_License_Plate_Detection.py', label='License Plate Detection', icon='🚘')
            elif category == 'Natural Language Processing':
                st.caption(f'2 / {total} projects available')
                st.page_link('pages/10_Spam_Detection.py', label='Spam Detection', icon='✉️')
                st.page_link('pages/11_Customer_Complaint_Classification.py', label='Customer Complaint Classification', icon='💬')
            elif category == 'Recommendation Systems':
                st.caption(f'2 / {total} projects available')
                st.page_link('pages/12_Fashion_Recommendation.py', label='Fashion Recommendation System', icon='🛍️')
                st.page_link('pages/13_Job_Recommendation.py', label='Job Recommendation System', icon='💼')
            elif category == 'Time Series':
                st.caption(f'2 / {total} projects available')
                st.page_link('pages/14_Sales_Forecasting.py', label='Sales Forecasting', icon='📈')
                st.page_link('pages/15_Electricity_Forecasting.py', label='Electricity Demand Forecasting', icon='⚡')
            elif category == 'Data Visualization':
                st.caption(f'2 / {total} projects available')
                st.page_link('pages/16_Supply_Chain_Analysis.py', label='Supply Chain Analysis', icon='📦')
                st.page_link('pages/17_Financial_Data_Analysis.py', label='Financial Data Analysis', icon='📊')
            elif category == 'AI Agents':
                st.caption(f'2 / {total} projects available')
                st.page_link('pages/18_AI_Supply_Chain_CrewAI.py', label='AI Supply Chain Analyst with CrewAI', icon='🤖')
                st.page_link('pages/19_AI_Financial_Analysis_Gemini.py', label='AI Financial Analysis with Gemini', icon='🤖')
            else:
                st.caption(f'2 / {total} projects available')
                st.page_link('pages/20_Bank_Churn_ANN.py', label='Bank Customer Churn Prediction with ANN', icon='🏦')
                st.page_link('pages/21_Human_Activity_LSTM.py', label='Human Activity Recognition with LSTM', icon='🏃')
