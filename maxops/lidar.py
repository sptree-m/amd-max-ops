"""LiDAR points -> ego BEV label grids. Only measured cells are labelled."""
import argparse
from pathlib import Path
import numpy as np

def rasterize(points, lidar_to_ego, grid, ground_z=(-0.25,0.20), obstacle_z=(0.25,3.0)):
    """Grid row is increasing ego x, column increasing ego y; range is horizontal metres."""
    p=np.asarray(points,dtype=np.float64);T=np.asarray(lidar_to_ego,dtype=np.float64)
    if p.ndim!=2 or p.shape[1]<3 or T.shape!=(4,4) or not np.isfinite(T).all() or not np.allclose(T[3],[0,0,0,1]):raise ValueError("Invalid point cloud / transform")
    if not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-4) or not np.isclose(np.linalg.det(T[:3,:3]),1,atol=1e-4):raise ValueError("Transform is not rigid")
    p=p[np.isfinite(p[:,:3]).all(axis=1),:3]
    p=p@T[:3,:3].T+T[:3,3]
    xmin,xmax,ymin,ymax,h,w=grid
    if not all(np.isfinite([xmin,xmax,ymin,ymax])) or xmax<=xmin or ymax<=ymin or not (isinstance(h,int) and isinstance(w,int) and 1<=h<=2048 and 1<=w<=2048):raise ValueError("Invalid BEV grid")
    if not (ground_z[0]<ground_z[1]<obstacle_z[0]<obstacle_z[1]):raise ValueError("Height range")
    valid=(p[:,0]>=xmin)&(p[:,0]<xmax)&(p[:,1]>=ymin)&(p[:,1]<ymax)
    p=p[valid]
    r=np.floor((p[:,0]-xmin)*h/(xmax-xmin)).astype(int);c=np.floor((p[:,1]-ymin)*w/(ymax-ymin)).astype(int)
    mask=np.full((h,w),255,np.uint8);dist=np.full((h,w),np.inf,np.float32)
    ground=(p[:,2]>=ground_z[0])&(p[:,2]<=ground_z[1])
    obj=(p[:,2]>=obstacle_z[0])&(p[:,2]<=obstacle_z[1])
    mask[r[ground],c[ground]]=0
    mask[r[obj],c[obj]]=1
    np.minimum.at(dist,(r[obj],c[obj]),np.linalg.norm(p[obj,:2],axis=1))
    dist[~np.isfinite(dist)]=np.nan
    return mask,dist

def cli():
    p=argparse.ArgumentParser();p.add_argument("--input",required=True,help="NPZ: image, points, lidar_to_ego")
    p.add_argument("--output",required=True);p.add_argument("--bounds",type=float,nargs=4,required=True,metavar=("XMIN","XMAX","YMIN","YMAX"))
    p.add_argument("--shape",type=int,nargs=2,required=True);p.add_argument("--scenario",action="append",default=[])
    a=p.parse_args()
    with np.load(a.input,allow_pickle=False) as z:
        mask,dist=rasterize(z["points"],z["lidar_to_ego"],[*a.bounds,*a.shape])
        image=z["image"]
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output,image=image,gt__mask=mask,gt__distance=dist,gt__scenario=np.array(a.scenario,dtype=str))
if __name__=="__main__":cli()
