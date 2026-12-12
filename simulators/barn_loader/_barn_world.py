"""Read the official BARN SDF and Dijkstra arrays. Reproduce geometry exactly in 2D."""

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

SDF_COMMIT = "bf5a226f6088ec96bf0d2dbee3253a8ea6119b83"
ARCHIVE_SHA256 = "195770d6176537c04658ef90d46a4bfea5a527f683e59aa30c55f06a747a9810"
START = np.array([-2.25,3.,1.57])
GOAL = np.array([-2.25,13.,1.57])
DT, SUBSTEP = .1, .01
TIME_LIMIT = 100.
GOAL_RADIUS = 1.
CLEARANCE = .02
FORWARD_SPEED = 2.
REVERSE_SPEED = -.5
MAX_YAW_SPEED = 1.57
ACCEL = (10., 20.)
BATCH_SIZE, HORIZON = 128, 40
BODY_LENGTH, BODY_WIDTH = .42, .33
HALFS = np.array([BODY_LENGTH/2.,BODY_WIDTH/2.])
BODY_RADIUS = float(np.linalg.norm(HALFS))
PATH_SPACING = .10
LOOKAHEAD = 1.5
PLAN_POINTS = 30
BEAM_COUNT, MIN_RANGE, MAX_RANGE = 100,.10,10.
FOV_HALF = 2.35619
SENSOR_OFFSET = np.array([-.065,0.])
STOPPING_CAP = max(.8,FORWARD_SPEED**2/(2.*ACCEL[0])+.50)
WORLDS = tuple(range(0,300,10))
SMOKE = (0,150,290)
TEN_WORLDS = (0,10,20,30,110,150,190,200,250,290)


def rotation(theta):
    c=np.cos(theta)
    s=np.sin(theta)
    return np.array([[c,-s],[s,c]])


def transform_pose(pose,command,times):
    """Exact ZOH unicycle arc under the frozen reachable-command contract."""
    times=np.asarray(times)
    turn=.5*command[1]*times
    distance=command[0]*times*np.sinc(turn/np.pi)
    yaw=pose[2]+turn
    return pose+np.stack([distance*np.cos(yaw),distance*np.sin(yaw),2.*turn],axis=-1)


def path_tangent(path):
    edges=np.diff(path,axis=0)
    thetas=np.arctan2(edges[:,1],edges[:,0])
    return np.r_[thetas,GOAL[2]]


def path_xy(cumulative,points,s):
    return np.column_stack([np.interp(s,cumulative,points[:,a]) for a in (0,1)])


def simplify_path(sequence):
    # Duplicate recorded grid nodes contribute zero to official arc length.
    required=np.r_[True,np.any(np.diff(sequence,axis=0)!=0.,axis=-1)]
    return sequence[required]


@dataclass(frozen=True)
class BarnWorld:
    index: int
    models: tuple
    centers: np.ndarray
    radii: np.ndarray
    official_world: Path
    official_path: Path
    path: np.ndarray
    cumulative: np.ndarray
    navigation_path: np.ndarray
    path_min_center_gap: float
    path_min_tangent_body_gap: float
    clear_targets_arc_s: np.ndarray | None = None
    clear_targets: np.ndarray | None = None

    @property
    def length(self):
        return float(self.cumulative[-1])

    def guidance(self,pose):
        # Match the original balanced nearest-node selection. A fixed arc-distance
        # from that same node defines the local target for each BR controller.
        route=self.navigation_path
        nearest=int(np.argmin(np.sum((route[:,:2]-pose[:2])**2,axis=1)))
        sample_s=min(nearest*PATH_SPACING,self.length)
        ideal_s=sample_s+LOOKAHEAD
        if ideal_s>=self.length:
            return GOAL.copy(), nearest, sample_s, self.length
        # The released route is a point path. Use a fixed, statically
        # validated path-node mask to avoid sending a physically colliding
        # tangent-pose target to one of the BR controllers.
        target_idx=int(np.searchsorted(self.clear_targets_arc_s,ideal_s))
        return self.clear_targets[target_idx], nearest, sample_s, self.clear_targets_arc_s[target_idx]

    def scan(self,pose):
        """Use the 100 registered beam slots and exact nearest ray-circle intersections."""
        angles=pose[2]+np.linspace(-FOV_HALF,FOV_HALF,BEAM_COUNT)
        directions=np.column_stack([np.cos(angles),np.sin(angles)])
        origin=pose[:2]+rotation(pose[2])@SENSOR_OFFSET
        delta=self.centers-origin
        norm_sq=np.sum(delta**2,axis=-1)
        # Column order remains the original SDF insertion order for nearest ties.
        along=directions@delta.T
        radicand=self.radii[None,:]**2-(norm_sq[None,:]-along**2)
        reach=np.sqrt(np.maximum(radicand,0.))
        entry=along-reach
        exit_=along+reach
        near=np.where(entry>=0.,entry,np.where(exit_>=0.,exit_,np.inf))
        near=np.where(radicand>=0.,near,np.inf)
        index=np.argmin(near,axis=1)
        distance=near[np.arange(BEAM_COUNT),index]
        mask=np.isfinite(distance)&(distance>=MIN_RANGE)&(distance<MAX_RANGE)
        ids=np.flatnonzero(mask)
        return origin+directions[ids]*distance[ids,None], ids

    def gap(self,pose):
        return self.gaps(np.asarray(pose)[None])[0]

    def gaps(self,poses):
        # Point-to-rectangle distance in body coordinates, then subtract the
        # real SDF cylinder radius. Positive is disjoint; negative is overlap.
        delta=self.centers[None,:,:]-poses[:,None,:2]
        c,s=np.cos(poses[:,2,None]),np.sin(poses[:,2,None])
        local_x=c*delta[...,0]+s*delta[...,1]
        local_y=-s*delta[...,0]+c*delta[...,1]
        return (np.hypot(np.maximum(np.abs(local_x)-HALFS[0],0.),
                         np.maximum(np.abs(local_y)-HALFS[1],0.))-self.radii[None,:]).min(axis=1)


def models_from_sdf(path):
    tree=ET.parse(path).getroot()
    world=tree.find("world")
    assert tree.tag=="sdf" and world is not None and not world.findall("include")
    centers,radii,names=[],[],[]
    for model in world.findall("model"):
        collision=model.findall("link/collision")
        assert len(collision)==1 and model.findtext("static")=="1" and model.find("plugin") is None
        shape=collision[0].find("geometry")
        assert len(shape)==1
        if shape.find("plane") is not None:
            assert model.get("name")=="ground_plane"
            continue
        solid=shape.find("cylinder")
        assert solid is not None and model.find("link/pose") is None and collision[0].find("pose") is None
        position=list(map(float,model.findtext("pose").split()))
        assert len(position)==6 and position[3]==position[4]==0.
        center=position[:2]
        radius=float(solid.findtext("radius"))
        assert radius==.075
        names.append(model.get("name"))
        centers.append(center)
        radii.append(radius)
    assert len(names)==len(set(names)) and len(centers)>100
    return tuple(names),np.asarray(centers),np.asarray(radii)


def load_world(root, index):
    sdf=root/f"world_{index}.world"
    file=root/"path_files"/f"path_{index}.npy"
    names,centers,radii=models_from_sdf(sdf)
    grid=np.load(file,allow_pickle=False)
    assert grid.ndim==2 and grid.shape[0]>5 and grid.shape[1]==2
    assert grid[0,1]==0 and grid[-1,1]==29 and np.isfinite(grid).all()
    # Official evaluator's path_coord_to_gazebo_coord.
    path=simplify_path(np.vstack([START[:2],.15*grid+[-4.575,5.075],GOAL[:2]]))
    distance=np.linalg.norm(np.diff(path,axis=0),axis=1)
    cumulative=np.r_[0.,np.cumsum(distance)]
    s=np.r_[np.arange(0.,cumulative[-1],PATH_SPACING),cumulative[-1]]
    navigation_xy=path_xy(cumulative,path,s)
    segment=np.minimum(len(path)-2,np.searchsorted(cumulative,s,side="right")-1)
    yaw=path_tangent(path)[segment]
    yaw[-1]=GOAL[2]
    navigation=np.column_stack([navigation_xy,yaw])
    src_dense_s=np.r_[np.arange(0.,cumulative[-1],.0125),cumulative[-1]]
    dense=path_xy(cumulative,path,src_dense_s)
    dense_seg=np.minimum(len(path)-2,np.searchsorted(cumulative,src_dense_s,side="right")-1)
    dense_yaw=path_tangent(path)[dense_seg]
    center_gap=float(np.min(np.linalg.norm(centers[None]-dense[:,None],axis=-1)-radii))
    world=BarnWorld(index,names,centers,radii,sdf,file,path,cumulative,navigation,center_gap,0.)
    tangent_margin=float(min(world.gaps(np.column_stack([dense,dense_yaw]))))
    assert center_gap>0. and world.gap(START)>CLEARANCE and world.gap(GOAL)>CLEARANCE,(index,tangent_margin)
    safe=world.gaps(navigation)>0.
    nearest_safe=np.searchsorted(s[safe],s[s+LOOKAHEAD<world.length]+LOOKAHEAD)
    assert safe[-1] and len(nearest_safe)>0 and max(nearest_safe)<safe.sum()
    assert float(np.max(s[safe][nearest_safe]-s[s+LOOKAHEAD<world.length]))<=2.0+1e-12
    return BarnWorld(index,names,centers,radii,sdf,file,path,cumulative,navigation,center_gap,tangent_margin,
                     s[safe],navigation[safe])


def hold_check(world,pose,command):
    """Sample the shared 0.01 s physical grid and refine uncertain near-contact intervals."""
    common=np.linspace(0.,DT,round(DT/SUBSTEP)+1)
    gaps=world.gaps(transform_pose(pose,command,common))
    minimum=float(min(gaps))
    if minimum<=0.:
        return 0.,True,True,False
    # A static disk/rigid rectangle distance is Lipschitz in body point speed.
    speed=abs(command[0])+BODY_RADIUS*abs(command[1])
    sizes=np.diff(common)
    left=common[:-1]
    left_gaps,right_gaps=gaps[:-1],gaps[1:]
    lower=.5*(left_gaps+right_gaps-speed*sizes)
    tolerance=2.5e-4
    uncertain=(lower<minimum-tolerance)|((lower<=CLEARANCE)&(minimum>=CLEARANCE))|(lower<=0.)
    # Refine close cases. The lower bound also exposes unresolved threshold cases.
    for _ in range(7):
        if not uncertain.any():
            return max(0.,minimum),False,minimum<CLEARANCE,False
        span=left[uncertain]
        size=sizes[uncertain]*.5
        low,high=left_gaps[uncertain],right_gaps[uncertain]
        middle=span+size
        dmid=world.gaps(transform_pose(pose,command,middle))
        minimum=min(minimum,float(min(dmid)))
        if minimum<=0.:
            return 0.,True,True,False
        left=np.r_[span,middle]
        sizes=np.r_[size,size]
        left_gaps=np.r_[low,dmid]
        right_gaps=np.r_[dmid,high]
        lower=.5*(left_gaps+right_gaps-speed*sizes)
        uncertain=(lower<minimum-tolerance)|((lower<=CLEARANCE)&(minimum>=CLEARANCE))|(lower<=0.)
    unresolved=bool(np.any(lower<=0.) or (minimum>=CLEARANCE and np.any(lower<CLEARANCE)))
    return max(0.,minimum),False,minimum<CLEARANCE,unresolved


def barn_score(no_contact_arrival, traversal_s, length):
    ot=length/FORWARD_SPEED
    return float(ot/np.clip(traversal_s,2.*ot,8.*ot)) if no_contact_arrival else 0.
