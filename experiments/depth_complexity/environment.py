"""Controlled planar and spatial variants, with exact integration snapshots."""
from copy import deepcopy
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from . import GROUPS, ROOT


def model_xml(group):
    if group not in GROUPS:
        raise ValueError(f'unknown scene {group}')
    tree = ET.fromstring((ROOT / 'src/physical_prior/planar_push.xml').read_text())
    tree.set('model', f'depth_complexity_{group}')
    if group == 'S0':
        wrist = tree.find(".//body[@name='wrist_link']")
        wrist.remove(wrist.find('joint'))
        actuators = tree.find('actuator')
        actuators.remove(actuators.find("velocity[@name='wrist_velocity']"))
    if group in ('S0', 'S1'):
        tree.find(".//geom[@name='block']").set('type', 'cylinder')
        tree.find(".//geom[@name='block']").set('size', f'{np.sqrt(.004 / np.pi)} .02')
        # Uniform circular support RMS radius, used by the same planar approximation.
        tree.find(".//joint[@name='object_yaw']").set('frictionloss', str(1.1772 * np.sqrt(.004 / (2*np.pi))))
    if group == 'S3':
        second = deepcopy(tree.find(".//body[@name='object']"))
        for element in second.iter():
            if 'name' in element.attrib:
                element.set('name', element.get('name') + '_1')
        tree.find('worldbody').append(second)
    if group == 'S4':
        for name in ('elbow', 'wrist'):
            tree.find(f".//joint[@name='{name}']").set('axis', '0 1 0')
        body = tree.find(".//body[@name='object']")
        for joint in list(body.findall('joint')):
            body.remove(joint)
        ET.SubElement(body, 'freejoint', name='object_free')
    # The fingertip can collide with the tabletop in every configuration.
    tree.find(".//geom[@name='finger']").set('contype', '3')
    tree.find(".//geom[@name='finger']").set('conaffinity', '3')
    for name in ('link1','link2','link3','finger_stem'):
        geom=tree.find(f".//geom[@name='{name}']")
        geom.set('contype','2'); geom.set('conaffinity','2')
    return ET.tostring(tree, encoding='unicode')


def rotation_vector(matrix):
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.asarray(matrix, dtype=float).reshape(9))
    if quat[0] < 0:
        quat *= -1
    length = np.linalg.norm(quat[1:])
    return 2 * quat[1:] if length < 1e-10 else quat[1:] * (2*np.arctan2(length, quat[0])/length)


class ComplexityEnv:
    def __init__(self, group):
        self.group = group
        self.spatial = group == 'S4'
        self.dimension = 3 if self.spatial else 2
        self.xml = model_xml(group)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.joint_names = ('shoulder', 'elbow') if group == 'S0' else ('shoulder', 'elbow', 'wrist')
        self.qids = np.array([self.model.jnt_qposadr[self.model.joint(n).id] for n in self.joint_names])
        self.dids = np.array([self.model.jnt_dofadr[self.model.joint(n).id] for n in self.joint_names])
        self.object_names = ('object', 'object_1') if group == 'S3' else ('object',)
        self.bodies = [self.model.body(n).id for n in self.object_names]
        self.geoms = [self.model.geom('block' + ('_1' if i else '')).id for i in range(len(self.bodies))]
        self.object_qpos, self.object_dofs = [], []
        for i in range(len(self.bodies)):
            names = ['object_free'] if self.spatial else [f'object_{axis}' + ('_1' if i else '') for axis in ('x', 'y', 'yaw')]
            if self.spatial:
                joint = self.model.joint(names[0]).id
                self.object_qpos.append(np.arange(self.model.jnt_qposadr[joint], self.model.jnt_qposadr[joint]+7))
                self.object_dofs.append(np.arange(self.model.jnt_dofadr[joint], self.model.jnt_dofadr[joint]+6))
            else:
                self.object_qpos.append(np.array([self.model.jnt_qposadr[self.model.joint(n).id] for n in names]))
                self.object_dofs.append(np.array([self.model.jnt_dofadr[self.model.joint(n).id] for n in names]))
        self.tip = self.model.site('tip').id
        self.finger = self.model.geom('finger').id
        self.spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.state_size = mujoco.mj_stateSize(self.model, self.spec)

    def save(self):
        value = np.empty(self.state_size)
        mujoco.mj_getState(self.model, self.data, value, self.spec)
        return value

    def restore(self, value):
        mujoco.mj_setState(self.model, self.data, np.asarray(value, float), self.spec)
        mujoco.mj_forward(self.model, self.data)

    def jacobian(self):
        jac = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jac, None, self.tip)
        return jac[:self.dimension, self.dids]

    def contacts(self):
        finger = np.zeros(len(self.geoms), dtype=bool)
        pair = False
        for c in self.data.contact:
            ids = {c.geom1, c.geom2}
            for i, geom in enumerate(self.geoms):
                finger[i] |= self.finger in ids and geom in ids
            pair |= len(self.geoms) == 2 and set(self.geoms).issubset(ids)
        return finger, pair

    def world(self):
        return {'eef': self.data.site_xpos[self.tip, :self.dimension].copy(),
                'positions': self.data.xpos[self.bodies, :self.dimension].copy(),
                'rotations': self.data.xmat[self.bodies].reshape(-1, 3, 3).copy()}

    def observation(self):
        tip_velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, self.tip, tip_velocity, 0)
        w = self.world()
        values = [*self.data.qpos[self.qids], *self.data.qvel[self.dids], *w['eef'], *tip_velocity[3:3+self.dimension]]
        finger, pair = self.contacts()
        for i, body in enumerate(self.bodies):
            velocity = np.zeros(6)
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
            rot = w['rotations'][i]
            orient = rot[:, :2].reshape(-1) if self.spatial else [rot[1, 0], rot[0, 0]]
            angular = velocity[:3] if self.spatial else velocity[2:3]
            values.extend([*w['positions'][i], *orient, *velocity[3:3+self.dimension], *angular, float(finger[i])])
        if len(self.bodies) == 2:
            values.append(float(pair))
        return np.asarray(values, np.float64)

    def effect(self, start, end):
        values = []
        for i in range(len(self.bodies)):
            relative = end['rotations'][i] @ start['rotations'][i].T
            change = rotation_vector(relative) if self.spatial else [np.arctan2(relative[1, 0], relative[0, 0])]
            values.extend([*(end['positions'][i]-start['positions'][i]), *change])
        values.extend(end['eef']-start['eef'])
        return np.asarray(values)

    def reset(self, seed, mode='contact'):
        if mode not in ('free', 'contact', 'multi'):
            raise ValueError('unknown exploration mode')
        rng = np.random.default_rng(seed)
        for _ in range(80):
            mujoco.mj_resetData(self.model, self.data)
            if self.spatial:
                target = np.array([rng.uniform(.035,.15), rng.uniform(-.09,.09), rng.uniform(.03,.047)])
                self.data.qpos[self.qids] = [0, -.8, 1.5]
                for _ in range(100):
                    mujoco.mj_forward(self.model, self.data)
                    error = target - self.data.site_xpos[self.tip]
                    if np.linalg.norm(error) < 1e-5:
                        break
                    jac = self.jacobian()
                    change = jac.T @ np.linalg.solve(jac@jac.T+1e-5*np.eye(3), error)
                    self.data.qpos[self.qids] = np.clip(self.data.qpos[self.qids]+np.clip(change,-.15,.15),-2.7,2.7)
                if np.linalg.norm(error) > 1e-3:
                    continue
            else:
                q = [rng.uniform(.35,1.2), rng.uniform(-2.1,-1.2)]
                if self.model.nu == 3:
                    q.append(rng.uniform(-.6,.6))
                self.data.qpos[self.qids] = q
            mujoco.mj_forward(self.model, self.data)
            tip = self.data.site_xpos[self.tip].copy()
            angle = rng.uniform(-np.pi,np.pi)
            direction = np.array([np.cos(angle),np.sin(angle)])
            yaw = angle + rng.uniform(-.4,.4)
            radius = np.sqrt(.004/np.pi) if self.group in ('S0','S1') else .04*abs(np.cos(angle-yaw))+.025*abs(np.sin(angle-yaw))
            distance = radius+.015+rng.uniform(.001,.004) if mode != 'free' else rng.uniform(.14,.19)
            for i, ids in enumerate(self.object_qpos):
                center = tip[:2]+direction*(distance+i*(2*radius+.001))
                if self.spatial:
                    self.data.qpos[ids] = [*center,.0201,np.cos(yaw/2),0,0,np.sin(yaw/2)]
                else:
                    self.data.qpos[ids] = [*center,yaw]
            mujoco.mj_forward(self.model,self.data)
            if self.valid() and all(c.dist >= -1e-4 for c in self.data.contact):
                self.direction = direction
                return self.observation()
        raise ValueError('could not sample a valid independent initial state')

    def valid(self):
        w = self.world()
        return bool(np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()
                    and np.max(np.abs(self.data.qvel)) < 30
                    and np.all(np.abs(self.data.qpos[self.qids]) < 2.78)
                    and np.all(np.abs(w['positions'][:,0]) < .60)
                    and np.all(np.abs(w['positions'][:,1]) < .38)
                    and self.link_clearance() >= -1e-3
                    and (not self.spatial or np.all(w['positions'][:,2] > -.005)))

    def link_clearance(self):
        """Lowest capsule support point relative to the table top (world z=0)."""
        lowest=[]
        for name in ('link1','link2','link3','finger_stem'):
            geom=self.model.geom(name).id
            axis=self.data.geom_xmat[geom].reshape(3,3)[:,2]
            lowest.append(self.data.geom_xpos[geom,2]-abs(axis[2])*self.model.geom_size[geom,1]-self.model.geom_size[geom,0])
        return float(min(lowest))

    def step(self, action):
        action = np.asarray(action,float)
        if action.shape != (self.model.nu,) or not np.isfinite(action).all():
            raise ValueError('invalid action')
        applied = np.clip(action,-1,1)
        self.data.ctrl[:] = 1.5*applied
        contact = np.zeros(len(self.bodies),bool)
        pair = False
        valid=True; clearance=self.link_clearance()
        for _ in range(25):
            mujoco.mj_step(self.model,self.data)
            f,p = self.contacts(); contact |= f; pair |= p
            valid &= self.valid(); clearance=min(clearance,self.link_clearance())
        mujoco.mj_forward(self.model,self.data)
        return {'state':self.observation(),'applied':applied.copy(),'contact':contact,
                'pair_contact':pair,'valid':valid and self.valid(),
                'link_clearance':min(clearance,self.link_clearance())}

    def explore_action(self, rng, mode, previous, noise):
        if mode == 'free':
            return np.clip(.85*previous+.15*rng.uniform(-.65,.65,self.model.nu),-1,1)
        velocity = self.direction * .085
        if self.spatial:
            # Bounded height variation keeps contact exploration near the support surface.
            velocity = np.r_[velocity, np.clip((.035-self.world()['eef'][2])*2,-.015,.015)]
        jac = self.jacobian()
        target = np.linalg.pinv(jac,rcond=.03) @ velocity / 1.5
        null = np.eye(self.model.nu)-np.linalg.pinv(jac,rcond=.03)@jac
        target += null@noise
        return np.clip(.5*previous+.5*target+rng.normal(0,.035,self.model.nu),-.85,.85)
