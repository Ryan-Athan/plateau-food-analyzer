import cv2
import numpy as np
from PIL import Image

def analyze(image):
    # Resize only the visualization, not the classifier input.
    vis=image.copy();vis.thumbnail((640,640)); rgb=np.array(vis.convert('RGB')); gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    small=cv2.resize(rgb,(100,100)); pixels=small.reshape(-1,3).astype('float32');cv2.setRNGSeed(42)
    _,labels,centers=cv2.kmeans(pixels,5,None,(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,30,.2),3,cv2.KMEANS_PP_CENTERS)
    counts=np.bincount(labels.ravel(),minlength=5); palette=[('#%02x%02x%02x'%tuple(centers[i].astype(int)),float(counts[i]/len(pixels))) for i in np.argsort(-counts)]
    edges=cv2.Canny(cv2.GaussianBlur(gray,(5,5),0),50,150); h,w=gray.shape; segmented=None
    if min(h,w)>=10:
        mask=np.zeros((h,w),np.uint8); x=max(1,int(w*.05)); y=max(1,int(h*.05))
        try:
            cv2.grabCut(rgb,mask,(x,y,w-2*x,h-2*y),np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),3,cv2.GC_INIT_WITH_RECT)
            segmented=rgb*np.isin(mask,[1,3])[:,:,None]
        except cv2.error: pass
    hist={k:np.bincount(rgb[:,:,i].ravel(),minlength=256) for i,k in enumerate(['Red','Green','Blue'])}
    return palette,hist,edges,segmented
