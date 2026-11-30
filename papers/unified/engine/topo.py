import numpy as np, sys
from scipy import ndimage
from skimage.measure import euler_number
f=sys.argv[1]; N=np.load(f).astype(int)
amb=N==-1; print(f, "ambiguous voxels",amb.sum())
if amb.any():   # fill each ambiguous voxel by nearest valid voxel (they sit on the fold surface)
    idx=ndimage.distance_transform_edt(amb,return_distances=False,return_indices=True); N=N[tuple(idx)]
def surf_patches(comp):
    # connected patches of comp on the box surface (unfold: label each face, then merge across shared edges via a padded shell)
    S=np.zeros_like(comp); S[[0,-1]]=1; S[:,[0,-1]]=1; S[:,:,[0,-1]]=1
    lab,k=ndimage.label(comp&S.astype(bool),structure=np.ones((3,3,3))); return k
res={}
for val in (4,6):
    lab,k=ndimage.label(N==val)
    out=[]
    for c in range(1,k+1):
        comp=lab==c; chi=euler_number(comp,connectivity=1)
        cl,ck=ndimage.label(~comp,structure=np.ones((3,3,3)))
        border=set(np.unique(np.concatenate([cl[0].ravel(),cl[-1].ravel(),cl[:,0].ravel(),cl[:,-1].ravel(),cl[:,:,0].ravel(),cl[:,:,-1].ravel()])))-{0}
        cav=ck-len(border); out.append(dict(size=int(comp.sum()),chi=int(chi),cavities=int(cav),b1=int(1+cav-chi),boundary_patches=surf_patches(comp)))
    res[val]=out; print(f"N={val}: {k} component(s)"); [print("   ",o) for o in out]
