import re, joblib
import numpy as np
import pandas as pd
from pathlib import Path
def parse_difficulty(s):
    m = re.match(r'\s*T(\d)([+-]?)', str(s))
    if not m:
        return np.nan
    return int(m.group(1)) + {'+': 0.33, '-': -0.33, '': 0.0}[m.group(2)]


def naismith_h(d_km, up_m, down_m=None):
    return d_km / 5 + up_m / 600


bundle=joblib.load(Path(__file__).with_name('hiking_model.joblib'))
final_model=bundle['personalized']; route_model=bundle['route_only']; PERS_FEATURES=bundle['features']; BASE_FEATURES=bundle['base_features']; SHRINK_K=bundle['shrink_k']
DIFFICULTIES=['T1', 'T2', 'T3', 'T3+', 'T4', 'T4+', 'T4-', 'T5', 'T5+', 'T5-', 'T6', 'T6+', 'T6-']
def hhmm(h):
    m=int(round(h*60)); return f'{m//60} h {m%60:02d} min'
def predict_hike(dist,up,down,elev,diff,past=None):
    if not all(np.isfinite([dist,up,down,elev])) or not (1<=dist<=60 and 0<=up<=5000 and 0<=down<=5000 and diff in DIFFICULTIES):
        raise ValueError('Enter a valid route within the training filter ranges.')
    x=pd.DataFrame([dict(dist_km=dist,uphill=up,downhill=down,max_elevation=elev,diff_score=parse_difficulty(diff),up_per_km=up/dist)])
    if past:
        d,u,t=past
        if not all(np.isfinite([d,u,t])) or not (1<=d<=60 and 0<=u<=5000 and .25<=t<=16 and .8<=d/t<=8):
            raise ValueError('Enter valid previous hike distance, gain and moving time.')
        x['user_f']=np.log(t/naismith_h(d,u))/(1+SHRINK_K)
        x['user_n']=1
        return float(np.exp(final_model.predict(x[PERS_FEATURES]))[0])
    return float(np.exp(route_model.predict(x[BASE_FEATURES]))[0])
