"""Re-run existing v2 plots with fixed calibrated observer opacity and T=20 K."""
from pathlib import Path
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
source_file = here / 'observable_dust_mass_v2.py'
source = source_file.read_text()
root = here / 'experiments/stellar_mass_grid_full_v1'

# Fixed across every stellar mass AND both observing wavelengths.
k13 = 0.973209        # cm^2/g at 1.3 mm
beta = 1.969134
t_obs = 20.0           # K

# The original observable_dust_mass() uses survey kappa internally.
# Convert its result by exactly kappa_survey / kappa_new.
override = f'''
from DiscEvolution.observables import (
    kappa_nu_obs as _survey_kappa,
    observable_dust_mass as _survey_mass,
)
T_obs = {t_obs!r}
def kappa_nu_obs(nu):
    nu13 = frequency_from_wavelength(0.13)
    return {k13!r} * (nu / nu13)**{beta!r}
def observable_dust_mass(flux_d2, nu, T):
    return _survey_mass(flux_d2, nu, T) * (_survey_kappa(nu) / kappa_nu_obs(nu))
'''

anchor = 'opacity = Birnstiel2018()'
assert source.count(anchor) == 1, 'Could not find opacity initialization'
assert 'CappedDSHARPOpacity' in source, 'Apply the 100-cm opacity cap first'
source = source.replace(anchor, anchor + '\n' + override, 1)

runs = sorted(root.glob('mstar*/'))
assert len(runs) == 5, f'Expected 5 runs, got {len(runs)}'

for run in runs:
    inp = run / 'output'
    figs = run / 'figures_fixed_beta1p969_T20K'
    assert len(list(inp.glob('*.h5'))) == 1, f'Expected one HDF5 in {inp}'
    figs.mkdir(exist_ok=True)
    code = source
    for old, new in [
        ('"output_Sachdeva_v2_psi0p01"', str(inp)),
        ('"figures_Sachdeva_v2_psi0p01_mass"', str(figs)),
    ]:
        if old not in code and 'mass' in old:
            old = '"figures_Sachdeva_v2_psi0p01"'
        assert code.count(old) == 1, f'Missing/nonunique path: {old}'
        code = code.replace(old, repr(new), 1)

    print(f'\n===== {run.name} =====\nPlot folder: {figs}', flush=True)
    exec(compile(code, str(source_file), 'exec'), {
        '__file__': str(source_file), '__name__': '__main__'
    })
    plt.close('all')
    print(f'Finished: {len(list(figs.glob("*.png")))} PNG files', flush=True)

print('\nAll five stars plotted with fixed beta=1.969134 and T_obs=20 K.')
