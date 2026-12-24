"""PandaSet camera + world-point smoke-test adapter (NOT official benchmark).
Input point clouds must be converted from a trusted source to plain NPY [N,3].
"""
import argparse,json
from pathlib import Path
import numpy as np
from .lidar import rasterize

def rotation(pose):
    q=np.array([pose["heading"][k] for k in ("w","x","y","z")],float)
    if not np.isfinite(q).all() or not np.isclose(np.linalg.norm(q),1,atol=1e-4):raise ValueError("Invalid pose quaternion")
    w,x,y,z=q/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def camera_basis(pose):
    up=rotation(pose).T@np.array([0.,0.,1.])
    forward=np.array([0.,0.,1.])-up[2]*up
    forward/=np.linalg.norm(forward)
    return np.stack([forward,np.cross(up,forward),up])

def project_lut(basis, height, intrinsics, original_hw, image_hw, grid):
    xmin,xmax,ymin,ymax,h,w=grid
    x,y=np.meshgrid(xmin+(np.arange(h)+.5)*(xmax-xmin)/h,ymin+(np.arange(w)+.5)*(ymax-ymin)/w,indexing="ij")
    ego=np.stack([x,y,np.full_like(x,-height)],axis=-1)
    cam=ego@basis
    zz=cam[...,2];good=zz>0
    safe=np.where(good,zz,1.)
    oh,ow=original_hw;ih,iw=image_hw
    u=(cam[...,0]/safe*intrinsics["fx"]+intrinsics["cx"])*iw/ow
    v=(cam[...,1]/safe*intrinsics["fy"]+intrinsics["cy"])*ih/oh
    good&=(u>=0)&(u<iw)&(v>=0)&(v<ih)
    return np.stack([np.where(good,0,-1),np.where(good,v,0).astype(int),np.where(good,u,0).astype(int)],axis=-1)[None]

def world_to_ego(points,pose,basis,height):
    position=np.array([pose["position"][k] for k in ("x","y","z")])
    camera=(np.asarray(points)[:,:3]-position)@rotation(pose)
    return camera@basis.T+np.array([0.,0.,height])

def road_plane(ego):
    """Experimental LiDAR teacher only. Fit z=ax+by+c in the fixed camera grid.

    Use one low return per 2x2 m tile, so dense nearby scans cannot dominate.
    Require support across the central corridor and reject implausible fits.
    """
    x, y, z = ego.T
    region = (x >= 8) & (x < 32) & (abs(y) < 4) & (abs(z) < 1)
    points = ego[region]
    tile = np.floor(points[:, :2]/2).astype(int)
    anchors = []
    for key in np.unique(tile, axis=0):
        group = points[(tile == key).all(axis=1)]
        if len(group) >= 8:
            anchors.append(group[np.argsort(group[:, 2])[len(group)//5]])
    if len(anchors) < 8:
        raise ValueError("Insufficient road support")
    x, y, z = np.asarray(anchors).T
    design = np.column_stack((x, y, np.ones_like(x)))
    keep = np.ones(len(z), dtype=bool)
    for _ in range(4):
        if (keep.sum() < 8 or np.ptp(x[keep]) < 6 or np.ptp(y[keep]) < 3
                or np.linalg.matrix_rank(design[keep]) < 3):
            raise ValueError("Insufficient road coverage")
        plane = np.linalg.lstsq(design[keep], z[keep], rcond=None)[0]
        residual = z - design @ plane
        median = np.median(residual)
        keep = abs(residual - median) <= max(0.10, 3*np.median(abs(residual - median)))
    if not np.isfinite(plane).all() or np.linalg.norm(plane[:2]) > .12 or abs(plane[2]) > .6:
        raise ValueError("Implausible road plane")
    return plane


def relative_height(ego, plane):
    """Keep BEV coordinates and the static image LUT unchanged."""
    points = ego.copy()
    points[:, 2] -= ego[:, :2] @ plane[:2] + plane[2]
    return points


def convert(source,output,scene_splits,frames=(0,20),height=2.0,grid=(2.,34.,-16.,16.,32,32),image_hw=(64,96), *, fit_road=False):
    from PIL import Image
    source=Path(source);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if fit_road and any(output.iterdir()):
        raise ValueError("Fitted labels require a fresh output directory")
    if len(set(scene_splits.values()))!=len(scene_splits):raise ValueError("Scene reused across splits")
    if "train" not in scene_splits:
        raise ValueError("A training scene must anchor the fixed LUT")
    first=source/scene_splits["train"]/"camera/front_camera"
    read=lambda p:json.loads(p.read_text())
    intr=read(first/"intrinsics.json");basis=camera_basis(read(first/"poses.json")[frames[0]])
    with Image.open(first/f"{frames[0]:02}.jpg") as im:original_hw=im.height,im.width
    lut=project_lut(basis,height,intr,original_hw,image_hw,grid);np.save(output/"lut.npy",lut)
    stats=[]
    for split,scene in scene_splits.items():
        cam=source/scene/"camera/front_camera"
        if not all(np.isclose(read(cam/"intrinsics.json")[k],intr[k],rtol=.001) for k in ("fx","fy","cx","cy")):raise ValueError("Different intrinsics: fixed LUT invalid")
        poses=read(cam/"poses.json");dest=output/split;dest.mkdir(exist_ok=True)
        for f in frames:
            with Image.open(cam/f"{f:02}.jpg") as im:
                if (im.height,im.width)!=original_hw:raise ValueError("Image resolution differs")
                image=np.asarray(im.convert("RGB").resize(image_hw[::-1]),np.float32).transpose(2,0,1)[None,None]/255.
            points=np.load(source/scene/"lidar"/f"{f:02}.npy",allow_pickle=False)
            ego=world_to_ego(points,poses[f],basis,height)
            if fit_road:
                plane = road_plane(ego)
                ego = relative_height(ego, plane)
            mask,distance=rasterize(ego,np.eye(4),grid)
            invisible=lut[0,:,:,0]<0;mask[invisible]=255;distance[invisible]=np.nan
            if not np.any(mask==1) or not np.any(mask==0):raise ValueError(f"No usable ground/obstacle labels: {scene}/{f}")
            np.savez_compressed(dest/f"{scene}-{f:02}.npz",image=image,gt__mask=mask,gt__distance=distance,gt__scenario=np.array(["pandaset"]))
            stats.append({"split":split,"scene":scene,"frame":f,"points":len(points),"ground_cells":int((mask==0).sum()),"occupied_cells":int((mask==1).sum()),"unknown_cells":int((mask==255).sum())})
            if fit_road:
                stats[-1]["road_plane_abc"] = plane.tolist()
    (output/"manifest.json").write_text(json.dumps({"source":"PandaSet","approximate_camera_height_m":height,"grid":grid,"image_hw":image_hw,"samples":stats},indent=2))
    return stats

def cli():
    p=argparse.ArgumentParser();p.add_argument("source");p.add_argument("output");p.add_argument("--scenes",nargs=5,required=True);p.add_argument("--frames",nargs="+",type=int,default=[0,20]);p.add_argument("--height",type=float,default=2.0)
    p.add_argument("--fit-road", action="store_true", help="Experimental per-frame LiDAR teacher, use a new output directory")
    a=p.parse_args()
    print(json.dumps(convert(a.source,a.output,dict(zip(("train","validation","calibration","eval","holdout"),a.scenes)),a.frames,a.height,fit_road=a.fit_road),indent=2))
if __name__=="__main__":cli()
