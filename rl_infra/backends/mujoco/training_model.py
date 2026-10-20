"""Rebuild legacy MJCF inertials from the exact training URDF, retaining its collision approximations."""
import copy
import xml.etree.ElementTree as ET
import numpy as np
from rl_infra.environment.robot.kinematics import origin, quaternion_matrix


def inertial_values(link):
    node=link.find('inertial')
    if node is None:
        return 0.,np.zeros(3),np.zeros((3,3))
    mass=float(node.find('mass').get('value'))
    pos,rotation=origin(node)
    a=node.find('inertia').attrib
    tensor=np.array([[float(a[k]) for k in row] for row in
                     (('ixx','ixy','ixz'),('ixy','iyy','iyz'),('ixz','iyz','izz'))])
    return mass,pos,rotation@tensor@rotation.T


def convert(urdf_path, template_path):
    """Return XML, not a mutation of either source asset.

    Full inertia avoids the old eigenvector determinant/quaternion conversion
    ambiguity. MuJoCo 3.11 supports fullinertia without a quaternion attribute.
    """
    urdf=ET.parse(urdf_path).getroot(); template=ET.parse(template_path).getroot()
    links={n.get('name'):n for n in urdf.findall('link')}
    collisions={b.get('name'):b.findall('geom') for b in template.iter('body')}
    joints=urdf.findall('joint'); children={}; child_names=set()
    for j in joints:
        children.setdefault(j.find('parent').get('link'),[]).append(j)
        child_names.add(j.find('child').get('link'))
    roots=set(links)-child_names
    if len(roots)!=1: raise ValueError('Expected one URDF root')
    xml=ET.Element('mujoco',model='go2_training_urdf')
    ET.SubElement(xml,'compiler',angle='radian',autolimits='true',fusestatic='false',inertiafromgeom='false')
    xml.append(copy.deepcopy(template.find('option')))
    xml.append(copy.deepcopy(template.find('default')))
    world=ET.SubElement(xml,'worldbody')
    fmt=lambda a:' '.join(format(float(x),'.17g') for x in np.asarray(a).reshape(-1))
    from rl_infra.environment.robot.kinematics import matrix_quaternion
    def body(name,parent,joint=None):
        b=ET.SubElement(parent,'body',name=name)
        if joint is None: ET.SubElement(b,'freejoint')
        else:
            pos,rot=origin(joint); b.set('pos',fmt(pos)); b.set('quat',fmt(matrix_quaternion(rot)))
            if joint.get('type')=='revolute':
                limit=joint.find('limit')
                ET.SubElement(b,'joint',name=joint.get('name'),type='hinge',
                    axis=joint.find('axis').get('xyz'),range=f"{limit.get('lower')} {limit.get('upper')}",
                    damping='0',armature='0',frictionloss='0')
            elif joint.get('type')!='fixed': raise ValueError('Unsupported joint type')
        mass,pos,tensor=inertial_values(links[name])
        if mass>0:
            ET.SubElement(b,'inertial',mass=str(mass),pos=fmt(pos),
                fullinertia=fmt([tensor[0,0],tensor[1,1],tensor[2,2],tensor[0,1],tensor[0,2],tensor[1,2]]))
        for geom in collisions.get(name,[]): b.append(copy.deepcopy(geom))
        for j in children.get(name,[]): body(j.find('child').get('link'),b,j)
    body(roots.pop(),world)
    for geom in template.find('worldbody').findall('geom'): world.append(copy.deepcopy(geom))
    ET.SubElement(world,'light',pos='0 0 3',dir='0 0 -1',diffuse='.8 .8 .8')
    actuators=ET.SubElement(xml,'actuator')
    for j in joints:
        if j.get('type')=='revolute':
            effort=j.find('limit').get('effort')
            ET.SubElement(actuators,'motor',name=j.get('name'),joint=j.get('name'),gear='1',ctrlrange=f'-{effort} {effort}')
    ET.indent(xml)
    return ET.tostring(xml,encoding='unicode')+'\n'


def verify_inertials(model, urdf_path):
    from rl_infra.backends.mujoco.model import GHOST_PREFIX
    import mujoco
    maxima=dict(mass_kg=0.,com_m=0.,inertia_kg_m2=0.)
    checked=0; total=0.
    for link in ET.parse(urdf_path).getroot().findall('link'):
        mass,pos,tensor=inertial_values(link)
        if mass<=0: continue
        i=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,link.get('name'))
        if i<0: raise ValueError(f'Missing training link: {link.get("name")}')
        rot=quaternion_matrix(model.body_iquat[i])
        actual=rot@np.diag(model.body_inertia[i])@rot.T
        maxima['mass_kg']=max(maxima['mass_kg'],abs(model.body_mass[i]-mass))
        maxima['com_m']=max(maxima['com_m'],float(np.max(np.abs(model.body_ipos[i]-pos))))
        maxima['inertia_kg_m2']=max(maxima['inertia_kg_m2'],float(np.max(np.abs(actual-tensor))))
        checked+=1; total+=mass
    # The display-only reference copy carries the same inertials again; it is not part of the
    # policy robot and must not be counted as a mass surplus.
    display=sum(float(model.body_mass[i]) for i in range(model.nbody)
                if (mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,i) or '').startswith(GHOST_PREFIX))
    if maxima['mass_kg']>1e-8 or maxima['com_m']>1e-8 or maxima['inertia_kg_m2']>1e-7 or abs(model.body_mass.sum()-display-total)>1e-8:
        raise ValueError(f'Training-URDF inertial mismatch: {maxima}')
    return dict(status='passed',links_checked=checked,total_mass_kg=total,max_errors=maxima,
                display_copy_mass_kg=display,
                scope='URDF inertials only; simplified legacy collision geometry and engine contact models differ')
