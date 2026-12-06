"""Generate a known 3-D scene to test C independently of video dependencies."""
import numpy as np
from .cache import save_frame, finish_cache
from .common import output_directory
from .geometry import design_matrix


def create(args):
    if args.frames < 3 or args.points < 16:
        raise ValueError("Synthetic demo requires at least 3 frames and 16 points")
    out = output_directory(args.output)
    rng = np.random.default_rng(args.seed)
    width, height = 320, 240
    K = np.array([[230.,0.,160.],[0.,230.,120.],[0.,0.,1.]])
    # Persistent, nonplanar scene points, safely inside all frames.
    world = np.column_stack([rng.uniform(-1.5,1.5,args.points),
                             rng.uniform(-1.,1.,args.points),rng.uniform(5.,10.,args.points)])
    previous = None
    names=[]
    for index in range(args.frames):
        pose=np.eye(4);pose[0,3]=.08*index;pose[1,3]=.02*np.sin(index*.2)
        camera = world - pose[:3,3]
        pixels_h = camera @ K.T
        pixels = pixels_h[:,:2]/pixels_h[:,2:]
        depth=np.full((height,width),np.nan)
        for pixel,z in zip(pixels,camera[:,2]):
            x,y=np.rint(pixel).astype(int)
            if 1<=x<width-1 and 1<=y<height-1:
                depth[y-1:y+2,x-1:x+2]=z
        if not ((pixels[:,0]>2)&(pixels[:,0]<width-2)&(pixels[:,1]>2)&(pixels[:,1]<height-2)).all():
            raise ValueError("Demo scene moved outside image; reduce --frames")
        name=f"frame_{index:06d}.npz"
        save_frame(out/name,K=K,timestamp=index/20, first=previous if index else None,
                   second=pixels if index else None,depth=depth,gt_c2w=pose,
                   initial_c2w=pose if index==0 else None)
        names.append(name);previous=pixels
    finish_cache(out,names,{"source":"synthetic validation scene (not reported experiment data)",
                           "seed":args.seed,"video_fps":20,"resolution":[width,height]})
    return out
