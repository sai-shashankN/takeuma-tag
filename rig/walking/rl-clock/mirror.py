"""Sagittal reflection for the rig state and PPO observations and actions."""

import numpy as np
import torch
from tensordict import TensorDict

POLAR = np.array([1., -1., 1.])
AXIAL = -POLAR


def opposite(name):
    side, _, joint = name.partition("_")
    return ("right" if side == "left" else "left") + "_" + joint


def mirror_maps(model):
    qindex, vindex, aindex = [np.arange(n) for n in (model.nq, model.nv, model.nu)]
    qsign = np.ones(model.nq)
    vsign = np.ones(model.nv)
    asign = np.ones(model.nu)
    qsign[:7] = [*POLAR, 1., *AXIAL]
    vsign[:6] = [*POLAR, *AXIAL]
    for actuator in range(model.nu):
        name = model.actuator(actuator).name
        mate = model.actuator(opposite(name)).id
        joint, other = (model.actuator_trnid[i, 0] for i in (actuator, mate))
        sign = (AXIAL * model.jnt_axis[joint]) @ model.jnt_axis[other]
        assert abs(sign) == 1.
        qindex[model.jnt_qposadr[joint]] = model.jnt_qposadr[other]
        qsign[model.jnt_qposadr[joint]] = sign
        vindex[model.jnt_dofadr[joint]] = model.jnt_dofadr[other]
        vsign[model.jnt_dofadr[joint]] = sign
        aindex[actuator], asign[actuator] = mate, sign
    return tuple((index, sign) for index, sign in zip((qindex, vindex, aindex), (qsign, vsign, asign)))


def mirror(values, mapping):
    index, sign = mapping
    return values[index] * sign



class Reflection:
    def __init__(self, rig, device):
        self.nu = rig.model.nu
        index, sign = mirror_maps(rig.model)[2]
        self.index = torch.as_tensor(index, device=device)
        self.sign = torch.as_tensor(sign, dtype=torch.float32, device=device)
        neutral = torch.as_tensor(rig.q0[rig.qadr], dtype=torch.float32, device=device)
        self.neutral_shift = self.servo(neutral) - neutral
        self.base_sign = torch.tensor([*POLAR, *AXIAL, *POLAR], dtype=torch.float32, device=device)
        self.tail_index = torch.tensor([1, 0, 3, 2, 5, 4, 7, 6, 8, 9, 10, 11], device=device)
        self.tail_sign = torch.tensor([1., 1., 1., 1., 1., 1., 1., 1., 1., -1., -1., 1.], device=device)
        self.steering_index = torch.tensor([1, 0, 2, 3, 4, 5], device=device)

    def servo(self, actions):
        return actions.index_select(-1, self.index) * self.sign

    def action(self, actions):
        return torch.cat((self.servo(actions[..., :self.nu]),
                          actions[..., self.nu:].index_select(-1, self.steering_index)), dim=-1)

    def observation(self, obs):
        nu = self.nu
        base = obs[..., :9] * self.base_sign
        q, v, a = obs[..., 9:9 + 3 * nu].split(nu, dim=-1)
        tail = obs[..., 9 + 3 * nu:21 + 3 * nu]
        history = obs[..., 21 + 3 * nu:].index_select(-1, self.steering_index)
        tail = tail.index_select(-1, self.tail_index) * self.tail_sign
        return torch.cat((base, self.servo(q) + self.neutral_shift, self.servo(v), self.servo(a),
                          tail, history), dim=-1)


def augment(env, obs=None, actions=None):
    if obs is not None:
        policy = obs["policy"]
        reflected = env.reflection.observation(policy)
        obs = TensorDict({"policy": torch.cat((policy, reflected))}, batch_size=[2 * len(policy)])
    if actions is not None:
        actions = torch.cat((actions, env.reflection.action(actions)))
    return obs, actions
