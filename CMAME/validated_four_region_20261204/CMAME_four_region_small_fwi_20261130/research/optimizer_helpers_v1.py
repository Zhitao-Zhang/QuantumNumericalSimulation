"""Unchanged numerical helpers extracted from the verified parent runner."""
import numpy as np
def check(ok,message):
    if not ok:raise RuntimeError(message)

def wave(path):
    a = np.loadtxt(path, delimiter=',', skiprows=1)
    check(a.shape == (2601, 8) and np.isfinite(a).all(), 'wave shape/finite')
    check(np.max(abs(a[:, 0] - np.arange(2601)*.0001)) < 1e-12, 'wave time')
    return a[:, 2:].ravel()

def fd(plus, minus, g, p, epsilon, cfg):
    numerical = (plus['J']-minus['J'])/(2*epsilon)
    analytical = float(np.asarray(g)@p)
    error = abs(numerical-analytical)
    limit = cfg['FD_absolute_tolerance']+cfg['FD_relative_tolerance']*max(abs(numerical), abs(analytical))
    return dict(fd=numerical, adjoint=analytical, absolute_error=error,
                relative_error=error/max(abs(numerical),abs(analytical),1e-300),
                limit=limit, passed=bool(error <= limit))

def stopping(points, cfg):
    m = points[-1]
    out = dict(gradient_inf=float(np.max(abs(np.asarray(m['region_gradients'][-1])))),
               minimum_updates_pass=len(points)-1 >= cfg['minimum_updates'])
    out['gradient_pass'] = out['gradient_inf'] <= cfg['gradient_inf_tolerance']
    if len(points) > 1:
        prev = points[-2]
        out['last_step_inf'] = float(np.max(abs(np.asarray(m['theta'])-prev['theta'])))
        out['relative_J_change'] = abs(m['J']-prev['J'])/max(prev['J'], cfg['objective_change_floor'])
        out['step_pass'] = out['last_step_inf'] <= cfg['last_step_inf_tolerance']
        out['objective_change_pass'] = out['relative_J_change'] <= cfg['relative_objective_change_tolerance']
    else:
        out.update(step_pass=False, objective_change_pass=False)
    out['converged'] = all(out[k] for k in ['gradient_pass','minimum_updates_pass','step_pass','objective_change_pass'])
    return out

def bfgs(H, s, y, H0):
    sy = float(s@y)
    if sy <= 1e-10*np.linalg.norm(s)*np.linalg.norm(y):
        return H0.copy(), 'reset_nonpositive_or_tiny_curvature'
    V = np.eye(4)-np.outer(s,y)/sy
    Hn = V@H@V.T+np.outer(s,s)/sy
    Hn = .5*(Hn+Hn.T)
    check(np.linalg.eigvalsh(Hn)[0] > 0, 'BFGS positive definiteness')
    return Hn, 'BFGS'
