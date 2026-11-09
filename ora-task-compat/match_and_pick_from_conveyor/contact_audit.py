"""Private per-step contact evidence, never part of model feedback."""
import gzip,json,hashlib
import numpy as np
from formal_io import save,sha


class ContactAudit:
    def __init__(self,session,run):
        from pxr import UsdPhysics,PhysxSchema
        import omni.usd,carb
        self.session,self.run=session,run;self.steps=0;self.count=0;self.max_force=0.;self.errors=[]
        self.stream=gzip.open(run/'private-contact-samples.jsonl.gz','wt',compresslevel=1)
        self.rigid_stream=gzip.open(run/'private-rigid-state.jsonl.gz','wt',compresslevel=1)
        self.chain='0'*64;self.closed=False
        stage=omni.usd.get_context().get_stage()
        sensors=[str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI) and p.HasAPI(PhysxSchema.PhysxContactReportAPI)]
        self.filters=session.drive_diagnostics.contact_paths['left'][1]
        self.sensors=sensors
        self.rigid=session.environment.robot_manager.robot_key[0]._physics_sim_view.create_rigid_body_view(sensors)
        assert self.rigid.count==len(sensors)
        self.view=session.environment.robot_manager.robot_key[0]._physics_sim_view.create_rigid_contact_view(sensors,
            filter_patterns=[self.filters]*len(sensors),max_contact_data_count=65536)
        assert self.view.sensor_count==len(sensors) and self.view.filter_count==len(self.filters)
        assert not carb.settings.get_settings().get_as_bool('/physics/disableContactProcessing')
        original=session.environment.sim_step
        def step(*a,**k):
            result=original(*a,**k);self.sample();return result
        session.environment.sim_step=step
    def sample(self):
        try:
            def arr(v):return v.detach().cpu().numpy() if hasattr(v,'detach') else np.asarray(v)
            f,p,n,sep,count,start=map(arr,self.view.get_contact_data(dt=.004))
            self.steps+=1
            state={'step':self.session._clock(),'action':self.session.drive_diagnostics.context,
                'body_paths':self.sensors,'transforms_xyz_xyzw':arr(self.rigid.get_transforms()).tolist(),
                'raw_solver_velocities_linear_angular':arr(self.rigid.get_velocities()).tolist(),
                'previous_sha256':self.chain}
            data=json.dumps(state,sort_keys=True,separators=(',',':'),allow_nan=False)
            self.chain=hashlib.sha256(data.encode()).hexdigest();self.rigid_stream.write(data+'\n')
            for i,j in np.argwhere(count>0):
                a=int(start[i,j]);b=a+int(count[i,j]);self.count+=b-a
                self.max_force=max(self.max_force,float(np.abs(f[a:b]).max()))
                self.stream.write(json.dumps({'step':self.session._clock(),'actor0':self.sensors[i],'actor1':self.filters[j],
                    'forces_N':f[a:b].tolist(),'positions_m':p[a:b].tolist(),'normals':n[a:b].tolist(),
                    'normal_impulses_Ns':(f[a:b]*.004).tolist(),
                    'separations_m':sep[a:b].tolist()})+'\n')
        except Exception as exc:
            if len(self.errors)<10:self.errors.append(repr(exc))
    def summary(self):
        return {'sampled_steps':self.steps,'contact_points':self.count,'max_force_N':self.max_force,'errors':self.errors,
                'passed':bool(self.count>0 and self.max_force>.01 and not self.errors),
                'scope':'positive support contacts on original scene/robot; private per-step samples, not full continuous collision certificate'}
    def close(self):
        if self.closed:return
        self.closed=True;self.stream.close();self.rigid_stream.close()
        save(self.run/'private-contact-health.json',self.summary())
        save(self.run/'private-rigid-state-index.json',{'steps':self.steps,'last_chain_sha256':self.chain,
            'body_count':len(self.sensors),'raw_velocity_not_encoder_derivative':True,
            'state_sha256':sha(self.run/'private-rigid-state.jsonl.gz'),
            'contacts_sha256':sha(self.run/'private-contact-samples.jsonl.gz'),
            'errors':self.errors,'complete':not self.errors})
