"""Fresh comparison. Run only on an authorized local dataset. No historical metrics reused."""
import argparse, hashlib, json, random, time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from skimage.feature import hog
import joblib


# Reviewed near-duplicate pairs from the supplied visual review (2026-12-17).
REVIEWED = {'baklava/3158779.jpg': ('test', '63aa4c8a803ae9ecfd69df215629a2d55a3cb3687bf8d9adc548f8925bd15fb6'), 'baklava/3158786.jpg': ('train', 'feb4bfa0f69f901d4005227e633a14f1fcfd12035740b2c15067b9f714cb480f'), 'cannoli/1980830.jpg': ('validation', 'd147f85bde001444504df889d2cd1650d2069714448396d2f3367036472bf2ef'), 'cannoli/1982944.jpg': ('test', 'b9c2a4634f9cc5cd0b60b4133dfea506944e839596b36e37e18fb8a0de3e81a7')}
EXCLUDE = ['baklava/3158786.jpg', 'cannoli/1980830.jpg']

def file_digest(path):
    with Image.open(path) as im:
        a = np.asarray(im.convert('RGB'))
        return hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest()

def validate_reviewed(root, df):
    if df.path.duplicated().any() or df.sha256.duplicated().any():
        raise ValueError('Manifest contains repeated paths or exact image hashes.')
    if not df.split.isin(['train','validation','test']).all():
        raise ValueError('Invalid split in manifest.')
    for p, (sp, digest) in REVIEWED.items():
        if file_digest(root / p) != digest:
            raise ValueError(f'Reviewed image differs from submitted image: {p}')
        if p not in EXCLUDE:
            row = df[df.path == p]
            if len(row) != 1 or row.iloc[0]['split'] != sp or row.iloc[0]['sha256'] != digest:
                raise ValueError(f'Reviewed kept image mismatch: {p}')
    if df.path.isin(EXCLUDE).any():
        raise ValueError('Excluded near duplicates remain in the manifest.')
    counts = df.split.value_counts().to_dict()
    if counts != {'train':10492,'validation':2248,'test':2249}:
        raise ValueError(f'Unexpected reviewed split counts: {counts}')
    for p in df.itertuples(index=False):
        rel = Path(p.path)
        if rel.is_absolute() or '..' in rel.parts or file_digest(root / rel) != p.sha256:
            raise ValueError(f'Dataset changed or invalid path: {p.path}')
    return counts

def finalize_review(root, out):
    root, out = Path(root), Path(out)
    manifest = out/'split_manifest.csv'
    backup = out/'split_manifest_before_near_duplicate_review.csv'
    seal = out/'reviewed_manifest.json'
    if seal.exists():
        df = read_reviewed(root, out)
        print('Already finalized:', df.split.value_counts().to_dict(), flush=True)
        return
    if not manifest.is_file():
        raise FileNotFoundError('Run the initial dataset audit first.')
    original = manifest.read_bytes()
    df = pd.read_csv(manifest)
    if len(df) != 14991 or df.split.value_counts().to_dict() != {'train':10493,'validation':2249,'test':2249}:
        raise ValueError('Original split does not match the reviewed dataset. Stop and review.')
    for p,(sp,digest) in REVIEWED.items():
        row=df[df.path==p]
        if len(row)!=1 or row.iloc[0]['split']!=sp or row.iloc[0]['sha256']!=digest:
            raise ValueError(f'Original manifest mismatch: {p}')
    cleaned = df[~df.path.isin(EXCLUDE)].copy()
    counts = validate_reviewed(root, cleaned)
    if backup.exists() and backup.read_bytes() != original:
        raise ValueError('Existing backup differs. Stop; do not overwrite it.')
    backup.write_bytes(original)
    cleaned.to_csv(manifest, index=False)
    note = (
        'Visual review of two cross-split dHash candidates: both are near duplicates.\n'
        'Excluded baklava/3158786.jpg (train) and cannoli/1980830.jpg (validation).\n'
        'Kept both test images and all other original split assignments.\n'
        'Previous audit: 9 exact duplicates excluded; no corrupt images reported.\n'
        'Source: Food-101, Bossard et al. (ECCV 2014); Kaggle kmader/food41.\n'
        'https://www.kaggle.com/datasets/kmader/food41\n'
        'https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/\n'
        'Capture/source group metadata was not assessed; dHash can miss other duplicates.\n'
        'Image rights and Kaggle distribution terms not fully verified. Use only if authorized; no redistribution.\n'
        'Custom split, not official Food-101 test benchmark. Results are provisional with these limitations.\n'
    )
    (out/'audit_reviewed.txt').write_text(note, encoding='utf-8')
    seal.write_text(json.dumps({'sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(), 'counts':counts,'excluded':EXCLUDE,'status':'provisional','group_review':'metadata unavailable; not verified'},indent=2),encoding='utf-8')
    print('Review finalized:', counts, 'total:', len(cleaned), flush=True)
    print('Original images unchanged. Reviewed manifest saved. Results remain provisional.', flush=True)

def read_reviewed(root, out):
    manifest = out/'split_manifest.csv'
    seal=json.loads((out/'reviewed_manifest.json').read_text(encoding='utf-8'))
    if hashlib.sha256(manifest.read_bytes()).hexdigest()!=seal['sha256']:
        raise ValueError('Reviewed manifest has changed. Stop and review again.')
    df=pd.read_csv(manifest)
    validate_reviewed(root, df)
    return df

def run(root, out, epochs=3):
    import torch
    from torch import nn
    from torch.utils.data import Dataset, DataLoader
    from torchvision import models, transforms
    import matplotlib.pyplot as plt
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(42)
    root=Path(root); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    classes=json.loads((Path(__file__).resolve().parents[1]/'data/classes.json').read_text())['classes']
    if (out/'reviewed_manifest.json').exists():
        df=read_reviewed(root,out)
        print('Using frozen reviewed split:',df.split.value_counts().to_dict(),flush=True)
    elif (out/'split_manifest.csv').exists():
        print('Existing manifest retained. Run --finalize-review after review.');return
    else:
        rows=[]; seen={}; duplicates=[]; corrupt=[]
        for i,c in enumerate(classes):
            for p in sorted((root/c).glob('*')):
                if p.suffix.lower() not in {'.jpg','.jpeg','.png','.webp'}: continue
                try:
                    with Image.open(p) as im: a=np.asarray(im.convert('RGB')); digest=hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest()
                except (OSError,ValueError): corrupt.append(str(p)); continue
                if digest in seen:
                    if seen[digest]!=i: raise ValueError(f'Identical image with conflicting labels: {p}')
                    duplicates.append(str(p)); continue
                seen[digest]=i; rows.append((p.relative_to(root).as_posix(),i,digest))
        df=pd.DataFrame(rows,columns=['path','label','sha256']); df['split']=''
        official=root.parent/'official_split.csv'
        if official.exists():
            m=pd.read_csv(official).set_index('path').split; df['split']=df.path.map(m)
            if not df.split.isin(['train','test']).all(): raise ValueError('Official split incomplete')
            tr,va=train_test_split(df.index[df.split=='train'],test_size=.2,stratify=df.loc[df.split=='train','label'],random_state=42);df.loc[va,'split']='validation'; protocol='official test retained (exact duplicates excluded)'
        else:
            tr,rest=train_test_split(df.index,test_size=.3,stratify=df.label,random_state=42);va,te=train_test_split(rest,test_size=.5,stratify=df.loc[rest,'label'],random_state=42);df.loc[tr,'split']='train';df.loc[va,'split']='validation';df.loc[te,'split']='test';protocol='new custom stratified split'
        df.to_csv(out/'split_manifest.csv',index=False); (out/'audit.json').write_text(json.dumps({'protocol':protocol,'duplicates_removed':duplicates,'corrupt':corrupt,'near_duplicate_and_group_review':'Required before treating scores as final'},indent=2))
        print('Manifest saved. Complete visual review before training.');return
    parts={s:df[df.split==s].reset_index(drop=True) for s in ['train','validation','test']}
    def features(part):
        return np.array([hog(np.asarray(Image.open(root/p).convert('L').resize((96,96))),pixels_per_cell=(12,12),cells_per_block=(2,2),feature_vector=True) for p in part.path])
    print('Extracting HOG features...',flush=True)
    X={s:features(parts[s]) for s in ['train','validation']}; Y={s:p.label.to_numpy() for s,p in parts.items()}; results=[]; models_ml={}
    for name,m in [('Dummy',DummyClassifier(strategy='most_frequent')),('HOG + Linear SVM',make_pipeline(StandardScaler(),LinearSVC(random_state=42,max_iter=5000)))]:
        print('Training',name,flush=True)
        t=time.perf_counter();m.fit(X['train'],Y['train']);elapsed=time.perf_counter()-t;pred=m.predict(X['validation']);path=out/('dummy.joblib' if name=='Dummy' else 'hog_svm.joblib');joblib.dump(m,path);models_ml[name]=m;results.append({'model':name,'val_macro_f1':f1_score(Y['validation'],pred,average='macro',zero_division=0),'train_seconds':elapsed,'checkpoint_bytes':path.stat().st_size})
    norm=transforms.Normalize([.485,.456,.406],[.229,.224,.225]); ev=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),norm]); train=transforms.Compose([transforms.Resize((224,224)),transforms.RandomHorizontalFlip(),transforms.RandomRotation(15),transforms.ToTensor(),norm])
    class DS(Dataset):
        def __init__(self,p,tf):self.p=p;self.tf=tf
        def __len__(self):return len(self.p)
        def __getitem__(self,i):
            row=self.p.iloc[i]
            with Image.open(root/row.path) as im:return self.tf(im.convert('RGB')),int(row.label)
    loaders={s:DataLoader(DS(p,train if s=='train' else ev),batch_size=32,shuffle=s=='train',num_workers=0) for s,p in parts.items()};device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model=models.resnet50(weights=models.ResNet50_Weights.DEFAULT);model.fc=nn.Linear(model.fc.in_features,len(classes));model.to(device);opt=torch.optim.AdamW(model.parameters(),lr=1e-4);loss=nn.CrossEntropyLoss()
    def predict(s):
        model.eval();pred=[]
        with torch.inference_mode():
            for x,y in loaders[s]:pred.extend(model(x.to(device)).argmax(1).cpu().tolist())
        return pred
    print('Training ResNet50 on',device,flush=True)
    best=-1;t=time.perf_counter(); checkpoint=out/'resnet50_comparison.pth'
    for epoch in range(epochs):
        model.train()
        for x,y in loaders['train']:
            opt.zero_grad();l=loss(model(x.to(device)),y.to(device));l.backward();opt.step()
        f=f1_score(Y['validation'],predict('validation'),average='macro',zero_division=0); print(epoch+1,f)
        if f>best:best=f;torch.save({'model_state_dict':model.state_dict(),'classes':classes,'val_macro_f1':f},checkpoint)
    results.append({'model':'ResNet50','val_macro_f1':best,'train_seconds':time.perf_counter()-t,'checkpoint_bytes':checkpoint.stat().st_size}); selected=max(results,key=lambda r:r['val_macro_f1'])['model'];print('Selected on validation:',selected)
    # One final evaluation of frozen candidates; do not tune on test outputs.
    Xtest=features(parts['test']);model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True)['model_state_dict'])
    for r in results:
        name=r['model'];t=time.perf_counter();p=predict('test') if name=='ResNet50' else models_ml[name].predict(Xtest);r.update(test_accuracy=accuracy_score(Y['test'],p),test_macro_f1=f1_score(Y['test'],p,average='macro',zero_division=0),test_prediction_seconds=time.perf_counter()-t,selected_on_validation=name==selected)
        slug=name.replace(' ','_').replace('+','');(out/f'{slug}_report.json').write_text(json.dumps(classification_report(Y['test'],p,labels=list(range(len(classes))),target_names=classes,output_dict=True,zero_division=0),indent=2));ConfusionMatrixDisplay.from_predictions(Y['test'],p,labels=list(range(len(classes))),display_labels=classes,xticks_rotation=90);plt.tight_layout();plt.savefig(out/f'{slug}_confusion.png',dpi=180);plt.close();err=parts['test'].copy();err['predicted']=p;err[err.label!=err.predicted].to_csv(out/f'{slug}_errors.csv',index=False)
    pd.DataFrame(results).to_csv(out/'model_comparison.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('output');p.add_argument('--epochs',type=int,default=3);p.add_argument('--finalize-review',action='store_true');a=p.parse_args()
    if a.finalize_review: finalize_review(a.dataset,a.output)
    else: run(a.dataset,a.output,a.epochs)
