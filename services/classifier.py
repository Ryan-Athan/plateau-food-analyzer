from pathlib import Path
import json
import torch
from torchvision import models, transforms
from torch import nn

def preprocess():
    return transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])])

def load_model(checkpoint, mapping):
    classes=json.loads(Path(mapping).read_text())['classes']
    if len(classes)!=15 or len(set(classes))!=15: raise ValueError('Expected 15 unique classes')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if list(ck['classes'])!=classes: raise ValueError('Checkpoint class order does not match classes.json')
    model=models.resnet50(weights=None); model.fc=nn.Linear(model.fc.in_features,len(classes)); model.load_state_dict(ck['model_state_dict']); model.to(device).eval()
    return model,classes,device

def predict(image,model,classes,device):
    with torch.inference_mode():
        probs=model(preprocess()(image.convert('RGB')).unsqueeze(0).to(device)).softmax(1)[0]; scores,ids=probs.topk(5)
    return [(classes[i],float(s)) for s,i in zip(scores.cpu(),ids.cpu())]
