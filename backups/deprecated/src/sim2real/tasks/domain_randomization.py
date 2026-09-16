# Archived: retired grouped/initialization DR contract.
"""Grouped DR math and hidden command dynamics, independent of Isaac imports."""
import math


GROUPS = ('c1', 'c2', 'c3', 'c4')
DYNAMICS = {'mass_scale', 'com_x', 'com_y', 'com_z', 'static_friction', 'dynamic_friction', 'restitution'}
ACTUATOR = {'stiffness_scale', 'damping_scale', 'motor_strength_scale', 'joint_offset',
            'actuator_bias', 'delay_seconds', 'target_tau'}
NOISE = {'motion_anchor_orientation', 'projected_gravity', 'base_ang_vel',
         'joint_pos_rel', 'joint_vel_rel', 'joint_pos', 'joint_vel'}


def level(config, group):
    return float(config.levels.get(group, config.level)) if config.enabled else 0.


def ramp_factor(config, iteration):
    if not config.ramp.enabled:
        return 1.
    return min(1., max(0., (iteration-config.ramp.warmup_iterations) /
                          (config.ramp.full_iterations-config.ramp.warmup_iterations)))


def validate_dr(c, control_dt, actor_terms):
    if c.encoder_group not in GROUPS or c.external_force_group not in GROUPS:
        raise ValueError('DR encoder_group/external_force_group must be c1/c2/c3/c4')
    if c.capability.get('enabled', False):
        if not c.enabled or c.ramp.enabled:
            raise ValueError('Grouped capability requires enabled DR and disabled linear ramp')
        if c.capability.get('initialization_prerequisite', {}).get('enabled', False):
            raise ValueError('Separate initialization prerequisite is not supported by this adapter')
        if c.capability['passing']['window_iterations'] < 1:
            raise ValueError('Capability window must be positive')
        if any(not 0 < c.capability['level_step'][g] <= 1 for g in GROUPS):
            raise ValueError('Capability group step must be in (0,1]')
    if c.ramp.enabled and not c.enabled:
        raise ValueError('DR ramp requires enabled DR')
    if (type(c.ramp.warmup_iterations) is not int or c.ramp.warmup_iterations < 0 or
            type(c.ramp.full_iterations) is not int or c.ramp.full_iterations <= c.ramp.warmup_iterations):
        raise ValueError('DR ramp requires 0 <= warmup_iterations < full_iterations')
    if not math.isfinite(c.initial_state_level) or not 0 <= c.initial_state_level <= 1:
        raise ValueError('initial_state_level must be in [0,1]')
    if not c.enabled and c.initial_state_level:
        raise ValueError('disabled DR requires zero initial_state_level')
    if set(c.levels)-set(GROUPS):
        raise ValueError('unknown DR group; expected c1/c2/c3/c4')
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in c.levels.values()):
        raise ValueError('group levels must be finite and in [0,1]')
    if not c.enabled and any(c.levels.values()):
        raise ValueError('disabled DR requires zero group levels')
    for name, fields, allowed in [('dynamics', c.dynamics, DYNAMICS), ('actuator', c.actuator, ACTUATOR),
                                  ('push_velocity', c.push_velocity, {'x','y'}),
                                  ('reset_pose',c.reset_pose,{'x','y','z','roll','pitch','yaw'}),
                                  ('reset_foot_position',c.reset_foot_position,{'x','y'})]:
        if set(fields)-allowed:
            raise ValueError(f'unknown {name} fields: {set(fields)-allowed}')
        for key, pair in fields.items():
            if len(pair) != 2 or not all(math.isfinite(v) for v in pair) or pair[0] > pair[1]:
                raise ValueError(f'{name}.{key}: expected finite ordered [min,max]')
            if key.endswith('_scale') and pair[0] <= 0:
                raise ValueError(f'{key} must be positive')
            if key in ('static_friction','dynamic_friction','restitution','delay_seconds','target_tau') and pair[0] < 0:
                raise ValueError(f'{key} must be nonnegative')
            if key == 'restitution' and pair[1] > 1:
                raise ValueError('restitution must be <= 1')
            if key == 'delay_seconds' and pair[1] > control_dt+1e-9:
                raise ValueError('delay_seconds must not exceed one control interval')
    if c.enabled and (set(c.dynamics) != DYNAMICS or set(c.actuator) != ACTUATOR):
        raise ValueError('enabled DR requires complete dynamics/actuator ranges; select randomization=go2_sim2real')
    if set(c.observation_noise)-NOISE:
        raise ValueError('unknown observation noise term')
    if c.enabled and set(c.observation_noise)-set(actor_terms):
        raise ValueError('observation noise terms must exist in actor observations')
    if any(not math.isfinite(v) or v < 0 for v in c.observation_noise.values()):
        raise ValueError('observation noise must be finite and nonnegative')
    pair = c.push_interval_s
    if len(pair) != 2 or not all(math.isfinite(v) for v in pair) or not 0 < pair[0] <= pair[1]:
        raise ValueError('push_interval_s must be positive and ordered')
    foot = c.foot_force
    if foot.enabled and not c.enabled:
        raise ValueError('foot_force requires enabled DR')
    for name, pair in [('magnitude_n',foot.magnitude_n),('interval_s',foot.interval_s)]:
        if len(pair)!=2 or not all(math.isfinite(x) for x in pair) or not 0 <= pair[0] <= pair[1]:
            raise ValueError('foot_force.'+name+': expected nonnegative ordered range')
    if not math.isfinite(foot.duration_s) or foot.duration_s < control_dt or foot.interval_s[0] <= foot.duration_s:
        raise ValueError('foot_force requires control_dt <= duration_s < minimum interval_s')
    if type(c.material_buckets) is not int or not 1 <= c.material_buckets <= 256:
        raise ValueError('material_buckets must be an integer in [1,256]')


def sample(bounds, strength, shape, device, nominal=0.):
    import torch
    lo, hi = bounds
    return nominal + strength*(torch.empty(shape, device=device).uniform_(lo,hi)-nominal)


class CommandRandomization:
    """Nominal target stays observable; delay/filter/bias stay hidden from actor.

    Delay uses stochastic rounding to physics substeps, as in the old action
    term. Each reset seeds both command buffers to prevent episode leakage.
    """
    def __init__(self, config, num_envs, joints, device, physics_dt, decimation):
        import torch
        self.config, self.device = config, device
        self.dt, self.decimation = physics_dt, decimation
        self.bias = torch.zeros(num_envs,joints,device=device)
        self.offset = torch.zeros_like(self.bias)
        self.previous = torch.zeros_like(self.bias)
        self.current = torch.zeros_like(self.bias)
        self.filtered = torch.zeros_like(self.bias)
        self.tau = torch.zeros(num_envs,device=device)
        self.delay = torch.zeros(num_envs,device=device,dtype=torch.long)
        self.substep = 0

    def reset(self, ids, nominal):
        import torch
        c, shape = self.config, nominal.shape
        c2, c3 = level(c,'c2'), level(c,'c3')
        for attr,key in [('bias','actuator_bias'),('offset','joint_offset')]:
            strength = level(c,c.encoder_group) if attr == 'offset' else c2
            getattr(self,attr)[ids] = sample(c.actuator[key],strength,shape,self.device)
        self.tau[ids] = sample(c.actuator['target_tau'],c3,(len(ids),),self.device)
        exact = sample(c.actuator['delay_seconds'],c3,(len(ids),),self.device)/self.dt
        floor = exact.floor()
        self.delay[ids] = (floor+(torch.rand_like(exact) < exact-floor)).long().clamp(max=self.decimation)
        self.filtered[ids] = nominal
        self.current[ids] = nominal+self.bias[ids]
        self.previous[ids] = self.current[ids]

    def process(self, nominal):
        alpha = (self.dt*self.decimation/self.tau.clamp(min=1e-9)).clamp(max=1.)[:,None]
        self.filtered.add_(alpha*(nominal-self.filtered))
        self.previous.copy_(self.current)
        self.current.copy_(self.filtered+self.bias)
        self.substep = 0

    def apply(self):
        import torch
        result = torch.where((self.substep < self.delay)[:,None], self.previous,self.current)
        self.substep += 1
        return result

    def actor_state(self, state):
        import torch
        result = dict(state)
        # Old default-joint-position randomization changes relative encoder
        # observations, never the reference trajectory or nominal target.
        result['joint_pos_rel'] = state['joint_pos_rel']-self.offset
        for key, amplitude in self.config.observation_noise.items():
            result[key] = result[key]+(2*torch.rand_like(result[key])-1)*amplitude*level(self.config,'c4')
        return result
