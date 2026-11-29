"""Connected liquid region for RoboDojo's upright local wuliangye/00000 bottle."""
import numpy as np


def cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


class BottleCavity:
    """Use the unobstructed centerline, actual particle height and first visible wall intersection.

    The bottle asset has a flat floor and an open neck on its local Z axis. The centerline
    and mouth checks reject shapes that do not have this profile instead of guessing a cavity.
    """
    tolerance = 1e-6
    bin_size = .005

    def __init__(self, triangles):
        self.tri = np.asarray(triangles, dtype=float)
        self.low = self.tri.min(axis=(0, 1))
        self.high = self.tri.max(axis=(0, 1))
        # A small off-axis probe avoids the tessellation seam at (0, 0). The centerline must
        # intersect only the floor, and the known neck must have a genuine annular lip.
        for xy in ((.001,.002), (-.004,.002), (.003,-.003)):
            hit = self._vertical_hits(xy)
            if len(hit) == 0 or np.max(np.abs(hit-self.low[2])) > self.tolerance:
                raise ValueError('Bottle has no validated open axis with a flat floor')
        for xy in ((.013,0),(-.013,0),(0,.013),(0,-.013)):
            hit = self._vertical_hits(xy)
            if len(hit)==0 or abs(hit.max()-self.high[2]) > self.tolerance:
                raise ValueError('Bottle top does not match the validated open lip')
        self.bins = []
        lo=self.tri[:,:,2].min(axis=1)
        hi=self.tri[:,:,2].max(axis=1)
        for i in range(1+int((self.high[2]-self.low[2])/self.bin_size)):
            z=self.low[2]+i*self.bin_size
            self.bins.append(self.tri[(lo<=z+self.bin_size)&(hi>=z)])

    def _vertical_hits(self, xy):
        tri=self.tri
        a=tri[:,1,:2]-tri[:,0,:2]
        b=tri[:,2,:2]-tri[:,0,:2]
        p=np.array(xy)-tri[:,0,:2]
        d=cross2(a,b)
        ids=np.abs(d)>1e-14
        u=cross2(p[ids],b[ids])/d[ids]
        v=cross2(a[ids],p[ids])/d[ids]
        hits=(u>=-1e-10)&(v>=-1e-10)&(u+v<=1+1e-10)
        t=tri[ids]
        return (t[:,0,2]+u*(t[:,1,2]-t[:,0,2])+v*(t[:,2,2]-t[:,0,2]))[hits]

    def radial_wall(self, z, direction):
        i=int(np.floor((z-self.low[2])/self.bin_size))
        tri=self.bins[i]
        zz=tri[:,:,2]
        tri=tri[(zz.min(axis=1)<=z)&(zz.max(axis=1)>z)]
        other=np.roll(tri,-1,axis=1)
        crossing=(tri[:,:,2] > z)!=(other[:,:,2] > z)
        a=tri[crossing]; b=other[crossing]
        intersections=a[:,:2]+(b[:,:2]-a[:,:2])*((z-a[:,2])/(b[:,2]-a[:,2]))[:,None]
        segments=intersections.reshape(-1,2,2)
        starts,ends=segments[:,0],segments[:,1]
        edges=ends-starts
        d=cross2(direction,edges)
        valid=np.abs(d)>1e-12
        t=cross2(starts[valid],edges[valid])/d[valid]
        u=cross2(starts[valid],direction)/d[valid]
        forward=t[(u>=-1e-8)&(u<=1+1e-8)&(t>1e-8)]
        return float(forward.min()) if len(forward) else None

    def classify(self, xyz):
        xyz=np.asarray(xyz,dtype=float)
        if xyz.ndim!=2 or xyz.shape[1]!=3 or not np.all(np.isfinite(xyz)):
            raise ValueError('Invalid bottle particle centers')
        state=np.zeros(len(xyz),np.int8)
        tol=self.tolerance
        candidates=np.flatnonzero(np.all((xyz>=self.low-tol)&(xyz<=self.high+tol),axis=1))
        for idx in candidates:
            p=xyz[idx]
            r=np.linalg.norm(p[:2])
            z=np.clip(p[2],self.low[2]+tol,self.high[2]-tol)
            wall=self.radial_wall(z,p[:2]/r if r>1e-12 else np.array([1.,0.]))
            if wall is None:
                state[idx]=-1
            elif r<=wall+tol:
                if r>=wall-tol or p[2]<=self.low[2]+tol or p[2]>=self.high[2]-tol:
                    state[idx]=-1
                else:
                    state[idx]=1
        return state
