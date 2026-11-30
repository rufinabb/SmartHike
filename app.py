import streamlit as st
from datetime import datetime, timedelta, time
from predictor import predict_hike, hhmm, naismith_h, DIFFICULTIES
st.set_page_config(page_title='SmartHike',page_icon='🏔️',layout='wide')
st.markdown('''<style>.hero{background:linear-gradient(120deg,#143b30,#477c62);color:white;padding:2.5rem;border-radius:20px;margin-bottom:1.5rem}.hero h1{color:white;font-size:3rem;margin:0}.hero p{color:#e0eee4}</style><div class="hero"><small>SMARTHIKE / INTELLIGENT TRAIL PLANNER</small><h1>Your adventure. Your pace.</h1><p>Personalized hiking time estimates learned from real hiking activity.</p></div>''',unsafe_allow_html=True)
a,b,c=st.columns(3)
a.metric('Eligible recorded hikes','9,176'); b.metric('Lower MAE vs Naismith','19.3%'); c.metric('Personalized holdout MAE','28 min')
plan,science=st.tabs(['Trail planner','Behind the model'])
with plan:
    left,right=st.columns(2)
    with left:
        st.subheader('01 / Your trail')
        d=st.number_input('Distance (km)',1.0,60.0,15.0)
        u=st.number_input('Elevation gain (m)',0,5000,1000)
        down=st.number_input('Elevation loss (m)',0,5000,1000)
        e=st.number_input('Maximum elevation (m)',-500,9000,2200)
        diff=st.selectbox('SAC difficulty',DIFFICULTIES,index=2)
        st.caption('T1: hiking · T2–T3: mountain hiking · T4–T6: alpine hiking.')
        st.subheader('02 / Your pace')
        personal=st.checkbox('Use a previous hike (optional)')
        past=None
        if personal:
            st.caption('Enter a completed hike from Garmin, Apple Watch or Strava manually.')
            pd=st.number_input('Previous distance (km)',1.0,60.0,12.0)
            pu=st.number_input('Previous elevation gain (m)',0,5000,800)
            pt=st.number_input('Previous moving time (hours)',0.25,16.0,2.5,step=0.25)
            past=(pd,pu,pt)
        st.subheader('03 / Your schedule')
        rest=st.slider('Planned breaks (minutes)',0,240,30,5)
        start=st.time_input('Start time',time(8,0))
    with right:
        st.subheader('Your hiking plan')
        try:
            t=predict_hike(d,u,down,e,diff,past)
            total=t+rest/60
            begin=datetime.combine(datetime.today().date(),start)
            finish=begin+timedelta(minutes=round(total*60))
            st.metric('Estimated moving time',hhmm(t))
            st.caption('Personalized model' if personal else 'Route-only model · no history needed')
            st.metric('Total time with breaks',hhmm(total))
            st.metric('Estimated finish',finish.strftime('%H:%M')+(' (+1 day)' if finish.date()!=begin.date() else ''))
            st.metric('Traditional Naismith estimate',hhmm(naismith_h(d,u)))
        except (ValueError,TypeError,OverflowError) as ex:
            st.error(str(ex))
        st.info('Plan with a buffer. Weather, fatigue, technical conditions and unplanned delays are not included. This is not a safety guarantee.')
with science:
    st.header('Why machine learning?')
    st.write('Supervised regression predicts moving time using route characteristics and optional past hiking performance. Personalization uses historical time ratios, not physiological measurements.')
    import pandas as pd
    results=pd.DataFrame({'Model':['Naismith','Linear regression','Random Forest','Gradient Boosting','Gradient Boosting + personalization'],'MAE (min)':[34.75,33.38,31.25,30.71,28.04],'R²':[.79,.83,.85,.85,.87]})
    st.subheader('Chronological holdout results')
    st.dataframe(results,hide_index=True)
    st.bar_chart(results.set_index('Model')['MAE (min)'])
    st.write('85.02% of personalized-model test predictions were within ±20% of observed time. Five-fold user-group validation: route-only ML MAE 32.6 minutes vs Naismith 38.3 minutes.')
    st.subheader('Data and limitations')
    st.markdown('[Hikr.org GPS tracks dataset](https://www.kaggle.com/datasets/roccoli/gpx-hike-tracks). 12,141 original records; 9,176 eligible after filtering and timestamp validation. Long or unusual hikes may be underestimated. The interface accepts one previous hike; evaluation histories may contain multiple hikes. Smartwatch data entry is manual. AI assisted development.')
