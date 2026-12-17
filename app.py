import hashlib
import io
import json
import os
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError
from services.nutrition import serving_grams, scale, search_food, food_details
from services.image_processing import analyze

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get('PLATEAU_DATA_ROOT', str(ROOT))).expanduser()
CHECKPOINT = DATA / 'models/resnet50_15foods_best.pth'
if not CHECKPOINT.is_file() and (ROOT / 'models/resnet50_15foods_best.pth').is_file():
    CHECKPOINT = ROOT / 'models/resnet50_15foods_best.pth'
st.set_page_config(page_title='Plateau | Food intelligence', page_icon='🍰', layout='wide', initial_sidebar_state='expanded')
st.markdown((ROOT/'assets/styles.css').read_text(encoding='utf-8'), unsafe_allow_html=True)
classes = json.loads((ROOT/'data/classes.json').read_text())['classes']
nutrition = pd.read_csv(ROOT/'data/nutrition.csv').set_index('class_name')
metrics = json.loads((ROOT/'reports/evaluation_metrics.json').read_text())
INK, MUTED, BLUE, GOLD, TEAL = '#21364C', '#536A7C', '#416F96', '#C18A21', '#358578'
PAGES = ['Home', 'Food Analysis', 'Model Performance', 'About']

def html(s):
    st.markdown(s, unsafe_allow_html=True)

def name(c):
    return str(nutrition.loc[c, 'display_name'])

def heading(kicker, title, description):
    html(f'<div class="page-heading"><div class="eyebrow">{escape(kicker)}</div><h1>{escape(title)}</h1><p>{escape(description)}</p></div>')

def section(title, description=''):
    html(f'<div class="section-heading"><h2>{escape(title)}</h2>{f"<p>{escape(description)}</p>" if description else ""}</div>')

def cards(items, style='metric-grid'):
    html(f'<div class="{style}">' + ''.join(f'<div class="metric-card"><span>{escape(k)}</span><strong>{escape(v)}</strong><small>{escape(d)}</small></div>' for k,v,d in items) + '</div>')

def footer():
    html('<footer class="plateau-footer"><strong>Plateau<span class="footer-dot">.</span></strong><span>Food intelligence</span><span>ResNet50 · 15 supported foods</span><span>Version 1.1</span></footer>')

def go(page):
    st.session_state.page = page

# Persist the photo independently of Streamlit's page-specific uploader widget.
# Widget keys may be cleaned up when the user visits another page.
PHOTO_KEY = 'plateau_uploaded_photo'
UPLOAD_REVISION = 'plateau_upload_revision'
if UPLOAD_REVISION not in st.session_state:
    st.session_state[UPLOAD_REVISION] = 0

def remember_upload(widget_key):
    upload = st.session_state.get(widget_key)
    if upload is None:
        st.session_state.pop(PHOTO_KEY, None)
    else:
        st.session_state[PHOTO_KEY] = {'name': upload.name, 'raw': upload.getvalue()}

def clear_photo():
    st.session_state.pop(PHOTO_KEY, None)
    # A new uploader key resets the native widget without assigning its value.
    st.session_state[UPLOAD_REVISION] += 1

@st.cache_resource
def model_resource(path, mtime):
    from services.classifier import load_model
    return load_model(path, ROOT/'data/classes.json')

@st.cache_data(show_spinner=False, max_entries=8)
def recognize(raw, path, mtime):
    from services.classifier import predict
    model, labels, device = model_resource(path, mtime)
    with Image.open(io.BytesIO(raw)) as im:
        return predict(im.convert('RGB'), model, labels, device), str(device)

@st.cache_data(show_spinner=False, max_entries=8)
def visual_features(raw):
    with Image.open(io.BytesIO(raw)) as im:
        return analyze(im.convert('RGB'))

@st.cache_data(ttl=3600, show_spinner=False)
def get_details(fdc_id, _key):
    return food_details(fdc_id, _key)

@st.cache_data(show_spinner=False)
def checkpoint_digest(path, mtime):
    with open(path, 'rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(file.read()).hexdigest()

def api_key():
    key = os.getenv('USDA_API_KEY','')
    if not key:
        try: key = st.secrets.get('USDA_API_KEY','')
        except Exception: pass
    return key if key != 'replace_with_your_own_key' else ''

def chart(data, spec):
    spec = {**spec, 'config': {'view': {'stroke': None}, 'axis': {'labelColor': MUTED, 'titleColor': MUTED, 'gridColor': '#E5E8E8', 'domain': False, 'tickColor':'#D4DDE0', 'labelFontSize':11, 'titleFontSize':11}, 'legend': {'labelColor': MUTED, 'titleColor': MUTED, 'orient':'bottom'}}, 'background':'transparent'}
    st.vega_lite_chart(data, spec, use_container_width=True, theme=None)

def lines(data, x, x_title, y, y_title, group, domain, colors, height=210, percent=False, x_axis=None):
    enc = {'x': {'field':x,'type':'quantitative','title':x_title,'axis':x_axis or {'tickMinStep':1}}, 'y':{'field':y,'type':'quantitative','title':y_title, 'axis':{'format':'.0%'} if percent else {}}, 'color':{'field':group,'type':'nominal','title':None,'scale':{'domain':domain,'range':colors}}, 'tooltip':[{'field':x,'type':'quantitative','title':x_title},{'field':group,'type':'nominal','title':'Series'},{'field':y,'type':'quantitative','title':y_title,'format':'.2%' if percent else ',.3f'}]}
    if percent: enc['y']['scale']={'domain':[0,1]}
    chart(data, {'height':height,'mark':{'type':'line','strokeWidth':2.5,'point':len(data)<20},'encoding':enc})

# Preserve editable nutrition selections across page navigation as well.
for _key in list(st.session_state.keys()):
    if _key.startswith(('food_', 'grams_')):
        st.session_state[_key] = st.session_state[_key]

with st.sidebar:
    html('<div class="plateau-brand"><span class="brand-symbol"><svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M20 4c-9 0-15 4-15 10a6 6 0 0 0 6 6c6 0 10-6 9-16Z"/><path d="M3 21 14 10"/></svg></span><div>Plateau<small>FOOD INTELLIGENCE</small></div></div><div class="nav-label">WORKSPACE</div>')
    page = st.radio('Navigation', PAGES, key='page', label_visibility='collapsed')
    html(f'<div class="sidebar-summary"><span class="status-dot"></span><strong>ResNet50</strong><small>{len(classes)} food classes · v1.1</small></div>')

if page == 'Home':
    with st.container(key='plateau_home'):
        left,right = st.columns([1.37,1], gap='large')
        with left:
            html('<div class="hero-copy"><span class="eyebrow">INTELLIGENT FOOD ANALYSIS</span><h1>Point at your plate.<br>See what is on it.</h1><p>Identify desserts and breakfast foods, explore nutrition for your chosen portion, and discover the visual details behind every photo.</p></div>')
            st.button('Analyze a meal', type='primary', on_click=go, args=('Food Analysis',), key='home_analyze')
            html('<p class="hero-hint">15 supported foods · JPG, PNG & WebP</p>')
        with right:
            html('<div class="home-model"><div class="card-kicker">MODEL OVERVIEW</div><h2>Recognition at a glance</h2><div class="home-stat-grid">'+''.join(f'<div class="home-stat"><span>{k}</span><strong>{v}</strong></div>' for k,v in [('Food classes',len(classes)),('Test accuracy',f"{metrics['accuracy']:.2%}"),('Training images',f"{metrics['train_images']:,}"),('Macro F1',f"{metrics['macro_f1']:.2%}")])+'</div><p class="model-note">Recorded evaluation · Custom held-out split</p></div>')
        features = [('01','Upload','Start with a clear photo of one supported food.'),('02','Recognize','Explore the top five matches and confidence scores.'),('03','Inspect','Review portion-based nutrition and visual features.')]
        html('<div class="home-features">'+''.join(f'<div class="home-feature"><span class="step-index">{i}</span><h2>{t}</h2><p>{d}</p></div>' for i,t,d in features)+'</div>')

elif page == 'Food Analysis':
    heading('ANALYSIS WORKSPACE','Food analysis','Upload a photo or explore nutrition by food name.')
    with st.expander('View supported foods (15)'):
        html('<div class="food-tags">'+''.join(f'<span>{escape(name(c))}</span>' for c in classes)+'</div>')
    uploader_key = f'plateau_uploader_{st.session_state[UPLOAD_REVISION]}'
    upload = st.file_uploader('Upload a food photo', type=['jpg','jpeg','png','webp'], help='One food per photo. Maximum 10 MB.', key=uploader_key, on_change=remember_upload, args=(uploader_key,))
    # A freshly recreated widget can be empty, while the retained photo is valid.
    # Do not overwrite the retained photo with None on ordinary page reruns.
    if upload is not None:
        remember_upload(uploader_key)
    photo = st.session_state.get(PHOTO_KEY)
    image, raw, predictions, device, model_error = None, None, [], '', ''
    if photo is not None:
        a, b = st.columns([3,1])
        with a:
            st.caption(f'Current photo: {photo["name"]} · retained while navigating')
        with b:
            st.button('Remove photo', key='plateau_remove_photo', on_click=clear_photo)
        try:
            raw = photo['raw']
            if len(raw)>10*1024*1024: raise ValueError('File too large')
            with Image.open(io.BytesIO(raw)) as im:
                if im.format not in ('JPEG','PNG','WEBP') or im.width*im.height>20_000_000: raise ValueError('Unsupported image')
                im.load(); image = im.convert('RGB')
        except (UnidentifiedImageError,OSError,ValueError,Image.DecompressionBombError):
            st.error('Cannot open this image. Choose a valid JPG, PNG or WebP under 10 MB and 20 megapixels.')
        if image is not None:
            if not CHECKPOINT.is_file(): model_error='Recognition is unavailable until the trained model is connected.'
            else:
                try:
                    with st.spinner('Recognizing food…'):
                        predictions, device = recognize(raw,str(CHECKPOINT),CHECKPOINT.stat().st_mtime_ns)
                except Exception as exc: model_error=f'Recognition could not start ({type(exc).__name__}). Check the model file and dependencies.'
    rec,nut,dip = st.tabs(['Recognition','Nutrition','Image processing'])
    with rec:
        if image is None:
            html('<div class="empty-state"><span class="eyebrow">READY TO ANALYZE</span><h2>Your results will appear here</h2><p>Add a supported food photo to see recognition scores and image details.</p></div>')
        else:
            a,b = st.columns([1,1.15],gap='large')
            with a:
                with st.container(border=True):
                    section('Your photo'); preview=image.copy(); preview.thumbnail((460,330)); st.image(preview); st.caption(f'{image.width:,} × {image.height:,} px · RGB')
            with b:
                with st.container(border=True):
                    if model_error:
                        section('Recognition unavailable'); st.warning(model_error)
                        with st.expander('Model setup'):
                            st.write('Copy your original trained checkpoint to:'); st.code(str(CHECKPOINT),language=None); st.caption('You can still use manual nutrition lookup and image processing.')
                    elif predictions:
                        label,score=predictions[0]
                        html(f'<div class="prediction"><span class="eyebrow">BEST MATCH</span><h2>{escape(name(label))}</h2><strong>{score:.1%}</strong><small>Model confidence · {escape(device.upper())}</small></div>')
                        section('Top five matches')
                        for c,p in predictions:
                            html(f'<div class="score-label"><span>{escape(name(c))}</span><strong>{p:.1%}</strong></div><div class="score-track"><div style="width:{min(100,max(0,p*100)):.2f}%"></div></div>')
                        st.caption('Confidence is not a guarantee of correctness.')
                        threshold_path=DATA/'reports/validated_threshold.json'
                        validated=False
                        if threshold_path.is_file():
                            try:
                                th=json.loads(threshold_path.read_text()); t=float(th['threshold']); validated=th.get('checkpoint_sha256')==checkpoint_digest(str(CHECKPOINT),CHECKPOINT.stat().st_mtime_ns) and 0<=t<=1
                                if validated and score<t: st.warning('Low confidence. Confirm the food manually.')
                            except (OSError,ValueError,TypeError,KeyError): pass
                        if not validated: st.caption('No validated rejection threshold is available. Please confirm the food.')
            st.caption('Only the 15 supported foods are recognized; unfamiliar foods may still receive high confidence scores.')
    with nut:
        section('Nutrition estimate','Confirm the food and set the portion you plan to analyze.')
        photo_key=hashlib.sha256(raw).hexdigest()[:16] if image is not None else 'manual'
        opts=[None]+classes
        with st.container(border=True):
            a,b=st.columns([1.4,1])
            with a:
                chosen=st.selectbox('Food',opts,index=opts.index(predictions[0][0]) if predictions else 0,format_func=lambda x:name(x) if x else 'Select a supported food',key='food_'+photo_key)
            if chosen:
                row=nutrition.loc[chosen]; reference=serving_grams(row.serving_size)
                with b: grams=st.number_input('Portion weight (g)',min_value=1.,max_value=2000.,value=reference,step=5.,key='grams_'+photo_key+'_'+chosen)
                st.caption(f'Local reference portion: {row.serving_size}')
            else:
                st.caption('Select a food to see its estimated nutrition. No food has been assumed.')
        if chosen:
            values,basis,source=row,reference,'Local reference table'; source_note='Approximate values; original nutrition reference is not documented.'
            key=api_key(); mapping_path=DATA/'data/nutrition_api_mapping.json'
            if not mapping_path.is_file(): mapping_path=ROOT/'data/nutrition_api_mapping.json'
            mapping=json.loads(mapping_path.read_text()) if mapping_path.exists() else {}; fdc_id=mapping.get(chosen)
            if key:
                with st.expander('Nutrition source · USDA FoodData Central'):
                    if st.button('Find matching USDA foods',key='search_'+chosen):
                        try: st.session_state['candidates_'+chosen]=search_food(row.display_name,key)
                        except RuntimeError as exc: st.warning(str(exc))
                    candidates=st.session_state.get('candidates_'+chosen,[])
                    if candidates:
                        selection=st.selectbox('Review reference food',[None]+candidates,format_func=lambda x:'Use mapped / local reference' if x is None else f'{x[1]} · {x[2]} · FDC {x[0]}',key='fdc_'+chosen)
                        if selection: fdc_id=selection[0]
                    st.caption('Choose a reference with a comparable recipe and ingredients.')
                if fdc_id:
                    try:
                        values,description=get_details(fdc_id,key); basis=100.; source='USDA FoodData Central'; source_note=f'{description} · FDC {fdc_id} · per 100 g reference'
                    except (RuntimeError,ValueError,KeyError,TypeError): st.warning('USDA reference unavailable. Using local estimates.')
            result=scale(values,grams,basis)
            cards([('Energy',f"{result['calories']:.0f} kcal",'Estimated'),('Protein',f"{result['protein_g']:.1f} g",'Per selected portion'),('Carbs',f"{result['carbs_g']:.1f} g",'Per selected portion'),('Fat',f"{result['fat_g']:.1f} g",'Per selected portion')])
            with st.container(border=True):
                section('Macronutrient breakdown','Grams in the selected portion · not daily targets')
                macros=[('Protein',result['protein_g'],TEAL),('Carbohydrates',result['carbs_g'],BLUE),('Fat',result['fat_g'],GOLD)]
                total=sum(x[1] for x in macros) or 1
                html('<div class="macro-track">'+''.join(f'<div style="background:{c};width:{v/total*100:.5f}%"></div>' for _,v,c in macros)+'</div>')
                for label,v,c in macros: html(f'<div class="macro-row"><span><i style="background:{c}"></i>{label}</span><strong>{v:.1f} g</strong><small>{v/total:.0%}</small></div>')
                st.caption('Proportions by macronutrient weight, excluding water and other constituents.')
            html(f'<div class="source-note"><strong>{escape(source)}</strong><span>{escape(source_note)} · Selected portion: {grams:g} g</span></div>')
            if not key: st.caption('Offline mode · USDA API not configured.')
            st.caption('Nutrition is an estimate based on a reference recipe and your selected weight, not a measurement from the photo.')
    with dip:
        if image is None: st.info('Upload a photo to explore its colors, edges and foreground.')
        else:
            try:
                with st.spinner('Extracting visual features…'): palette,hist,edges,seg=visual_features(raw)
                with st.container(border=True):
                    section('Dominant colors','K-means color clusters · share of sampled pixels')
                    html('<div class="palette-grid">'+''.join(f'<div><div class="swatch" style="background:{c}"></div><strong>{c.upper()}</strong><small>{p:.0%}</small></div>' for c,p in palette)+'</div>')
                with st.container(border=True):
                    section('RGB distribution','Pixel intensity · red, green and blue channels')
                    h=pd.DataFrame(hist).rename_axis('Intensity').reset_index().melt('Intensity',var_name='Channel',value_name='Pixels')
                    lines(h,'Intensity','Intensity','Pixels','Pixels','Channel',['Red','Green','Blue'],['#CB5557','#358578','#416F96'],200,x_axis={'values':[0,64,128,192,255]})
                a,b=st.columns(2,gap='medium')
                with a:
                    with st.container(border=True):
                        section('Edge detection','Gaussian blur + Canny'); im=Image.fromarray(edges); im.thumbnail((460,300)); st.image(im)
                with b:
                    with st.container(border=True):
                        section('Foreground estimate','GrabCut segmentation')
                        if seg is not None:
                            im=Image.fromarray(seg); im.thumbnail((460,300)); st.image(im)
                        else: st.info('Segmentation unavailable for this photo.')
                st.caption('Visual analysis is separate from food recognition and nutrition estimation.')
            except Exception as exc: st.warning(f'Visual analysis unavailable ({type(exc).__name__}). Try a different photo.')

elif page == 'Model Performance':
    heading('MODEL INSIGHTS','Model performance','Recorded ResNet50 evaluation on 2,250 held-out images · custom 70/15/15 split.')
    cards([(label,f'{metrics[k]:.2%}',desc) for label,k,desc in [('Accuracy','accuracy','Overall correct'),('Precision','macro_precision','Macro average'),('Recall','macro_recall','Macro average'),('F1-score','macro_f1','Macro average')]])
    overview,matrix_tab,comparison=st.tabs(['Training overview','Confusion matrix','Model comparison'])
    with overview:
        a,b=st.columns(2,gap='medium')
        for col,title,keys,is_pct in [(a,'Accuracy',['train_acc','val_acc'],True),(b,'Loss',['train_loss','val_loss'],False)]:
            with col:
                with st.container(border=True):
                    section(title,'Training vs. validation · 3 epochs')
                    df=pd.DataFrame({'Epoch':range(1,len(metrics['history'][keys[0]])+1),'Training':metrics['history'][keys[0]],'Validation':metrics['history'][keys[1]]}).melt('Epoch',var_name='Split',value_name='Value')
                    lines(df,'Epoch','Epoch','Value',title,'Split',['Training','Validation'],[BLUE,TEAL],200,percent=is_pct)
        html(f'<div class="source-note"><strong>Best validation accuracy: {metrics["val_accuracy"]:.2%}</strong><span>Recorded training results · 10,500 train / 2,250 validation / 2,250 test images</span></div>')
    with matrix_tab:
        with st.container(border=True):
            section('Confusion matrix','Actual labels in rows · predicted labels in columns · hover for details')
            payload=json.loads((ROOT/'reports/confusion_matrix.json').read_text()); labels=payload['classes']; counts=payload['counts']
            if labels!=classes or len(counts)!=len(classes) or any(len(row)!=len(classes) for row in counts): st.error('Confusion matrix class mapping is invalid.')
            else:
                mode=st.radio('Display values',['Counts','Row percentages'],horizontal=True,key='matrix_mode')
                display=[name(c) for c in labels]; total=sum(sum(row) for row in counts); correct=sum(row[i] for i,row in enumerate(counts))
                st.caption(f'{correct:,} correct · {total-correct:,} incorrect · {total:,} test images')
                data=pd.DataFrame([{'Actual':display[i],'Predicted':display[j],'Count':v,'Share':v/sum(row) if sum(row) else 0} for i,row in enumerate(counts) for j,v in enumerate(row)])
                field='Count' if mode=='Counts' else 'Share'; fmt='d' if field=='Count' else '.1%'; data['Label']=data[field].map(lambda v:format(v,fmt))
                base={'x':{'field':'Predicted','type':'ordinal','sort':display,'title':'Predicted food','axis':{'labelAngle':-45,'labelLimit':110,'labelOverlap':False}},'y':{'field':'Actual','type':'ordinal','sort':display,'title':'Actual food','axis':{'labelLimit':130}},'tooltip':[{'field':'Actual','type':'nominal'},{'field':'Predicted','type':'nominal'},{'field':'Count','type':'quantitative','format':'d'},{'field':'Share','type':'quantitative','title':'Row share','format':'.1%'}]}
                maximum=max(data[field]); chart(data,{'height':400,'encoding':base,'layer':[{'mark':{'type':'rect','stroke':'#FFFFFF','strokeWidth':1,'cornerRadius':2},'encoding':{'color':{'field':field,'type':'quantitative','title':mode,'scale':{'domain':[0,maximum],'range':['#F1F6FA','#A7C9DF','#244E76']},'legend':{'format':fmt}}}},{'mark':{'type':'text','fontSize':10},'encoding':{'text':{'field':'Label','type':'nominal'},'color':{'condition':{'test':f'datum.{field} > {maximum*.58}','value':'white'},'value':INK}}}]})
                st.download_button('Download matrix CSV',pd.DataFrame(counts,index=display,columns=display).rename_axis('Actual').to_csv(),'confusion_matrix.csv','text/csv')
                with st.expander('View matrix as table'):
                    st.dataframe(pd.DataFrame(counts,index=display,columns=display),use_container_width=True)
                st.caption('Source: saved notebook test matrix; transcribed counts verified against all per-class metrics. Not a new evaluation.')
        with st.container(border=True):
            section('Per-class performance','Precision, recall, F1-score and test support')
            rows=[]
            for i,c in enumerate(labels):
                tp=counts[i][i]; support=sum(counts[i]); predicted=sum(row[i] for row in counts); p=tp/predicted if predicted else 0; r=tp/support if support else 0; f=2*p*r/(p+r) if p+r else 0
                rows.append({'Food':name(c),'Precision':f'{p:.2%}','Recall':f'{r:.2%}','F1-score':f'{f:.2%}','Support':support})
            st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
    with comparison:
        section('Model comparison','Dummy baseline · HOG + SVM · ResNet50')
        path=DATA/'reports/comparison/model_comparison.csv'
        if path.exists():
            st.dataframe(pd.read_csv(path),use_container_width=True); st.caption('Separate reproducible experiment; historical metrics are not directly comparable.')
        else:
            html('<div class="empty-state"><span class="eyebrow">PENDING EVALUATION</span><h2>Comparison results are not available yet</h2><p>Run notebook 03 to evaluate the three models under a shared split. No comparison scores have been reported.</p></div>')
        with st.expander('Evaluation methodology'):
            st.write('The original split manifest was not saved. Historical metrics cannot establish a fair comparison with a new split. The comparison notebook implements a separate shared-split experiment.')

else:
    heading('ABOUT THE PRODUCT','About Plateau','A focused tool for food recognition, reference nutrition and visual analysis.')
    a,b=st.columns([1.25,1],gap='medium')
    with a:
        with st.container(border=True):
            section('How it works'); st.write('A fine-tuned ResNet50 identifies one of 15 supported foods. Reference nutrition is scaled to the portion you select. OpenCV provides separate visual analysis of the uploaded image.')
            section('Supported foods'); html('<div class="food-tags">'+''.join(f'<span>{escape(name(c))}</span>' for c in classes)+'</div>')
    with b:
        with st.container(border=True):
            section('Model & data'); html('<div class="detail-list"><div><span>Architecture</span><strong>ResNet50</strong></div><div><span>Dataset</span><strong>Food-101 subset</strong></div><div><span>Images</span><strong>15,000</strong></div><div><span>Input</span><strong>RGB · 224 × 224</strong></div></div>'); st.markdown('[Dataset source](https://www.kaggle.com/datasets/kmader/food41) · [USDA FoodData Central](https://fdc.nal.usda.gov/api-guide/)')
    with st.expander('Limitations and responsible use'):
        st.write('The classifier is limited to 15 food classes. Unknown foods, mixed meals and recipe variations may produce incorrect results. Nutrition is reference-based and depends on portion weight; it is not measured from a photo. Dataset licensing and labels must be reviewed before redistribution.')
    with st.expander('Project & research methodology'):
        st.write('Digital Image Processing and AI university project. Research question: How does transfer learning compare with a simple baseline and handcrafted features for 15-class food recognition under identical data splits?')
        st.caption('Python · PyTorch · Streamlit · OpenCV · scikit-learn')
footer()
