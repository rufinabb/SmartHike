import streamlit as st
from datetime import datetime, timedelta, time
from predictor import predict_hike, hhmm, naismith_h, DIFFICULTIES
st.set_page_config(page_title='SmartHike',page_icon='🏔️',layout='wide')
st.markdown("""<style>
.stApp {background:#f7f6f0;color:#173c30;} .block-container{max-width:1180px;padding-top:2rem;padding-bottom:3rem;}
[data-testid="stHeader"]{background:transparent;} h1,h2,h3,p,label,[data-testid="stMarkdownContainer"]{color:#173c30;}
.hero{background:linear-gradient(90deg,rgba(13,43,32,.92),rgba(13,43,32,.30)),url('https://images.unsplash.com/photo-1464822759023-fed622ff2c3b?auto=format&fit=crop&w=1800&q=85') center 48%/cover,#245440;color:white;padding:clamp(24px,5vw,64px);border-radius:24px;min-height:290px;display:flex;flex-direction:column;justify-content:center;margin-bottom:20px;}
.hero h1{color:white;font-size:clamp(32px,5vw,58px);letter-spacing:-2px;line-height:1.1;margin:18px 0;} .hero p{color:#e4eee6;max-width:480px;font-size:17px;} .hero small{letter-spacing:2px;color:#e4eee6;font-weight:600;}
.brand{font-size:22px;font-weight:800;letter-spacing:-.7px;margin-bottom:16px;}
[data-testid="stMetric"]{background:#fff;border:1px solid #e1e6dc;border-radius:16px;padding:18px;} [data-testid="stMetricValue"]{color:#245440;} [data-testid="stMetricLabel"]{color:#52685b;}
[data-testid="stVerticalBlockBorderWrapper"]{background:white;border-radius:20px;} [data-testid="stNumberInput"] input,[data-testid="stTimeInput"] input{color:#173c30;background:#f7f8f3;}
.stTabs [data-baseweb="tab-list"]{gap:20px;} .stTabs [data-baseweb="tab"]{color:#245440;font-weight:600;} .stTabs [data-baseweb="tab-highlight"]{background:#245440;}
.result{background:#e5ede3;border:1px solid #cbd9cb;border-radius:22px;padding:26px;color:#173c30;} .result .big{font-size:clamp(36px,5vw,56px);font-weight:750;letter-spacing:-2px;line-height:1.2;} .result .eyebrow{font-size:11px;letter-spacing:2px;font-weight:700;} .result .line{display:flex;justify-content:space-between;gap:12px;border-top:1px solid #bdcebf;padding:16px 0;} .result p{color:#52685b;} .result .line strong{white-space:nowrap;} .foot{font-size:12px;color:#52685b;margin-top:24px;}
@media(max-width:600px){.hero{min-height:240px}.result{padding:18px}.block-container{padding-left:1rem;padding-right:1rem;}}
</style><div class="brand">▲ SmartHike</div><div class="hero"><small>INTELLIGENT TRAIL PLANNER</small><h1>Your adventure.<br>Your pace.</h1><p>Plan your next hike with personalized time estimates learned from real hiking activity.</p></div>""",unsafe_allow_html=True)
a,b,c=st.columns(3)
a.metric('Eligible recorded hikes','9,176'); b.metric('Lower MAE vs Naismith · personalized','19.3%'); c.metric('Personalized holdout MAE','28 min')
plan,science=st.tabs(['Trail planner','Behind the model'])
with plan:
    left,right=st.columns(2)
    with left:
        st.subheader('01 / Your trail')
        st.caption('Tell us about the route you want to hike.')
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
            mode='Personalized model · previous hike' if personal else 'Route-only model · no history needed'
            finish_text=finish.strftime('%H:%M')+(' (+1 day)' if finish.date()!=begin.date() else '')
            st.markdown(f"""<div class="result"><div class="eyebrow">ESTIMATED MOVING TIME</div><div class="big">{hhmm(t)}</div><p>{mode}</p><div class="line"><span>☕ With planned breaks</span><strong>{hhmm(total)}</strong></div><div class="line"><span>⚑ Estimated finish</span><strong>{finish_text}</strong></div><div class="line"><span>Traditional Naismith estimate</span><strong>{hhmm(naismith_h(d,u))}</strong></div><svg viewBox="0 0 400 85" width="100%" aria-hidden="true"><g fill="none" stroke="#91ac96" opacity=".65">{''.join(f'<path d="M0 {i} Q70 {i-35} 140 {i} T280 {i} T420 {i}"/>' for i in range(10,110,12))}</g></svg></div>""",unsafe_allow_html=True)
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
    st.caption('Average prediction error in minutes · Lower is better')
    for _,r in results.sort_values('MAE (min)').iterrows():
        name=r['Model']; value=r['MAE (min)']; color='#28634a' if value==results['MAE (min)'].min() else '#a5b8ab'
        st.markdown(f'<div style="margin:12px 0;color:#173c30"><div style="display:flex;justify-content:space-between;gap:12px"><span>{name}</span><strong>{value:.2f}</strong></div><div style="height:18px;background:#e4e9e1;border-radius:5px;margin-top:6px"><div style="height:18px;width:{value/38*100:.2f}%;background:{color};border-radius:5px"></div></div></div>',unsafe_allow_html=True)
    x,y=st.columns(2)
    x.metric('Within ±20% of observed time','85.02%'); y.metric('Personalized model R²','0.87')
    st.write('85.02% of personalized-model test predictions were within ±20% of observed time. Five-fold user-group validation: route-only ML MAE 32.6 minutes vs Naismith 38.3 minutes.')
    st.subheader('Data and limitations')
    st.markdown('[Hikr.org GPS tracks dataset](https://www.kaggle.com/datasets/roccoli/gpx-hike-tracks). 12,141 original records; 9,176 eligible after filtering and timestamp validation. Long or unusual hikes may be underestimated. The interface accepts one previous hike; evaluation histories may contain multiple hikes. Smartwatch data entry is manual. AI assisted development.')

st.markdown('<div class="foot">SmartHike · Machine learning for the trail · Plan with a buffer.</div>',unsafe_allow_html=True)
