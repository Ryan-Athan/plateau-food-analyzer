import re, math
import requests
BASE='https://api.nal.usda.gov/fdc/v1'
KEYS={'calories':(1008,'KCAL'),'protein_g':(1003,'G'),'carbs_g':(1005,'G'),'fat_g':(1004,'G')}

def serving_grams(text):
    m=re.search(r'(\d+(?:\.\d+)?)\s*g\b',str(text));
    if not m or float(m[1])<=0: raise ValueError('Reference serving has no gram weight')
    return float(m[1])

def scale(values, grams, reference):
    if not math.isfinite(grams) or grams<=0 or reference<=0: raise ValueError('Invalid portion')
    return {k:float(values[k])*grams/reference for k in KEYS}

def _get(path,key,**params):
    # Do not expose request URLs (contain API key) in UI errors.
    try:
        r=requests.get(BASE+path,params={'api_key':key,**params},timeout=8); r.raise_for_status(); return r.json()
    except (requests.RequestException,ValueError) as exc: raise RuntimeError('USDA request unavailable; use local estimates.') from None

def search_food(query,key):
    data=_get('/foods/search',key,query=query,pageSize=8,dataType='SR Legacy,Survey (FNDDS),Foundation')
    return [(int(x['fdcId']),x['description'],x.get('dataType','')) for x in data.get('foods',[])]

def food_details(fdc_id,key):
    d=_get(f'/food/{int(fdc_id)}',key)
    if d.get('dataType') not in ('SR Legacy','Survey (FNDDS)','Foundation'): raise ValueError('Select a generic USDA food record')
    values={}
    for row in d.get('foodNutrients',[]):
        n=row.get('nutrient',{}); amount=row.get('amount')
        if amount is None: continue
        for k,(nid,unit) in KEYS.items():
            if n.get('id')==nid and str(n.get('unitName','')).upper()==unit and math.isfinite(float(amount)) and float(amount)>=0: values[k]=float(amount)
    if set(values)!=set(KEYS): raise ValueError('Record does not contain all four required nutrients')
    return values,d['description']
