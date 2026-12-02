"""Synthetic regression of the accepted-step ledger and full sink wrapper.
Run from repository root: python test_counter_clipping.py
No simulation files are written; a fake integrator supplies accepted states.
"""
import numpy as np
from types import SimpleNamespace as NS
from DiscEvolution.constants import AU, Mearth
from DiscEvolution.planet_sinks import (
    SolidSinkAccumulator, NonMonotoneAccretionError,
    integrate_with_solid_sink, annulus_overlap_areas,
)

class Abund:
    def __init__(self, data):
        self.data = np.array(data, dtype=float)
    def __iter__(self):
        return iter(('grain', 'ice'))

class FakeDisc:
    def __init__(self):
        self.R_edge = np.array([1., 2., 3., 4.])
        self.Ncells = 3
        self.Sigma = np.full(3, 1000.)
        self._eps = np.tile(np.array([.01,.05,.05])[:,None], (1,3))
        self._fm = np.full(3, 5/6)
        self._uf = np.ones(3)
        mobile = self._eps[:2].sum(0)
        self.chem = NS(ice=Abund(np.array([.4,.6])[:,None]*mobile),
                       gas=Abund(np.tile(np.array([.001,.002])[:,None], (1,3))))
        self._planetesimal = NS(ice_abund=Abund(np.array([.7,.3])[:,None]*self._eps[2]))
        self.star = NS(r_Hill=lambda R, Mp: np.full_like(R,.03))
    @property
    def Sigma_D(self):
        return self._eps*self.Sigma
    @property
    def dust_frac(self):
        return self._eps
    def _frag_velocity(self, x):
        return 1+x

class FakeModel:
    _f_gas = .1
    def __init__(self, disc, increments):
        self._disc = disc
        self.increments = increments
        self._peb_acc = NS(computeMdot=lambda R,M,return_radius: (np.ones_like(R), np.full_like(R,.1)))
    def integrate(self, dt, planets, accepted_step_callback, **kwargs):
        # Raw mass and chemistry follow the exact linear identities of the ODE.
        self.raw_states = []
        c0 = planets.M_core[0]*planets.X_core[:,0]
        e0 = planets.M_env[0]*planets.X_env[:,0]
        M0 = np.array([planets.M_core[0],planets.M_env[0]])
        initial_R = planets.R[0]
        total = np.zeros(5)
        gas = 0.
        gas_species = np.zeros(2)
        n = len(self.increments)
        def state(j):
            p,i,m,ie,me = total
            cg = .9*p+i+m-ie-me
            eg = .1*p+ie+me+gas
            c = c0 + .9*p*np.array([.4,.6]) + (i+m-ie-me)*np.array([.7,.3])
            e = e0 + .1*p*np.array([.4,.6]) + (ie+me)*np.array([.7,.3]) + gas_species
            return np.r_[initial_R-.02*j, M0+[cg,eg],c,e,total,gas,gas_species]
        y = state(0)
        accepted_step_callback(0.,y)
        for j,inc in enumerate(self.increments,1):
            total += inc
            gas += .0001
            gas_species += np.array([.000001,.000002])
            y = state(j)
            y_before = y.copy()
            accepted_step_callback(dt*j/n,y)
            np.testing.assert_array_equal(y,y_before)
            np.testing.assert_array_equal(accepted_step_callback.prev_y,y_before)
            self.raw_states.append(y.copy())
        planets.R = y[:1].copy()
        planets.M_core = y[1:2].copy()
        planets.M_env = y[2:3].copy()
        planets.X_core = y[3:5,None]/planets.M_core
        planets.X_env = y[5:7,None]/planets.M_env
        keys = accepted_step_callback.counter_names
        result = {key: np.array([v]) for key,v in zip(keys,total)}
        result.update(gas=np.array([gas]),gas_species=gas_species[:,None])
        return result

def make_planets():
    return NS(N=1,chem=True,R=np.array([2.5]), M_core=np.array([2.]),M_env=np.array([1.1]),
              X_core=np.array([[.4],[.6]]),X_env=np.array([[.1],[.2]]))

def run_case(label, increments):
    disc = FakeDisc()
    planets = make_planets()
    model = FakeModel(disc, increments)
    A = annulus_overlap_areas(disc.R_edge,1.,4.)/Mearth
    old = disc.Sigma_D.copy()
    gas_old = disc.Sigma*(1-disc.dust_frac.sum(0))
    species_p_old = disc.chem.ice.data*disc.Sigma
    species_pl_old = disc._planetesimal.ice_abund.data*disc.Sigma
    Z_old = (planets.X_core*planets.M_core + planets.X_env*planets.M_env).ravel()
    r = integrate_with_solid_sink(model, planets, 2*np.pi)
    inc = np.array(increments)
    applied = inc.copy()
    applied[:,:3] = np.maximum(applied[:,:3],0.)
    applied[:,3:] = np.clip(applied[:,3:],0.,applied[:,1:3])
    correction = (applied-inc).sum(0)
    np.testing.assert_allclose(list(r['counter_correction'].values()),correction,atol=1e-16,rtol=1e-10)
    np.testing.assert_allclose(list(r['absolute_counter_correction'].values()),np.abs(applied-inc).sum(0),atol=1e-16,rtol=1e-10)
    np.testing.assert_allclose([r['counters'][k][0] for k in r['counter_correction']],applied.sum(0),atol=1e-16)
    np.testing.assert_allclose([r['raw_counters'][k][0] for k in r['counter_correction']],inc.sum(0),atol=1e-16)
    np.testing.assert_allclose([r['Q_p'].sum(),r['Q_pl'].sum(),r['Q_pl_env'].sum()],
                               [applied[:,0].sum(),applied[:,1:3].sum(),applied[:,3:].sum()],atol=1e-16)
    loss = ((old-disc.Sigma_D)*A).sum(axis=1)
    np.testing.assert_allclose(loss,[0.,applied[:,0].sum(),applied[:,1:3].sum()],atol=1e-13)
    np.testing.assert_allclose(disc.Sigma*(1-disc.dust_frac.sum(0)),gas_old,rtol=1e-12)
    mass_gain = planets.M_core[0]+planets.M_env[0]-3.1
    np.testing.assert_allclose(mass_gain,applied[:,:3].sum()+r['counters']['gas'][0],atol=1e-13)
    gas_species = r['counters']['gas_species'][:,0]
    Z_new = (planets.X_core*planets.M_core + planets.X_env*planets.M_env).ravel()
    # Mobile ice is shared by pebbles and small dust. Small dust mass is unchanged.
    species_loss = ((species_p_old-disc.chem.ice.data*disc.Sigma)*A).sum(1)
    species_loss += ((species_pl_old-disc._planetesimal.ice_abund.data*disc.Sigma)*A).sum(1)
    np.testing.assert_allclose(Z_new-Z_old-gas_species,species_loss,atol=1e-13)
    np.testing.assert_allclose(r['core_mass_correction']+r['env_mass_correction'],correction[:3].sum(),atol=1e-16)
    assert r['retry_attempts'] == 0
    print(f'PASS {label}: {len(r["clipping_events"])} clipped increments; bulk correction={correction[:3].sum():.12e} Mearth')
    return r

if __name__=='__main__':
    # First case exercises the unchanged normal path.
    run_case('no clipping', [[.001,.002,.003,.0005,.001], [.001,.002,.003,.001,.001]])
    # Both planetesimal channels and pebble can decrease; later positive raw
    # increments must not be lost or double counted by changing prev_y.
    r = run_case('negative channels', [[.001,.002,.003,0.,0.], [-.00001,-.00002,-.00003,0.,0.], [.001,.002,.003,0.,0.]])
    assert len(r['clipping_events']) == 3
    # Destination clipping both directions; can redistribute core/envelope mass
    # even with no change to total accreted mass.
    run_case('destination bounds', [[.001,.002,.003,.001,.001], [.001,.002,.003,-.0002,.004]])
    run_case('negative channel and destination', [[.001,.002,.003,.001,.001], [.001,-.0001,.003,-.0002,.001]])
    # The default direct accumulator still rejects negative increments.
    disc=FakeDisc(); planets=make_planets(); model=FakeModel(disc,[[.001,-.0001,.003,0.,0.]])
    acc=SolidSinkAccumulator(model,planets,track_transfer_details=True)
    try:
        model.integrate(2*np.pi,planets,accepted_step_callback=acc)
    except NonMonotoneAccretionError:
        print('PASS legacy strict policy')
    else:
        raise AssertionError('Strict policy accepted a negative channel')
    print('ALL CLIPPING REGRESSIONS PASSED')
