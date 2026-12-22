"""
Synthetic sample of nebular emission-line spectra with a NIRSpec prism-like configuration.

For every object we draw a redshift, an electron temperature and density, an extinction coefficient, the ionic
abundances and an observed Hbeta flux. The line fluxes relative to Hbeta are computed in logarithmic scale with the
SpecSy flux equations:

    hydrogen:  log(F/F_Hbeta) = emis - f_lambda * cHbeta
    helium:    log(F/F_Hbeta) = log(He+/H+) + emis - f_lambda * cHbeta
    metals:    log(F/F_Hbeta) = 12+log(X/H) + emis - f_lambda * cHbeta - 12

where emis = log10(emissivity / emissivity_Hbeta) at the object's temperature and density (PyNeb), and f_lambda is
the extinction curve normalized at Hbeta.

A line is present if its observed wavelength falls in the spectrograph range and its S/N (peak amplitude over the
continuum sigma) is at least Hbeta_snr_min (the lowest Hbeta S/N). Objects with at least min_lines present lines are kept, with the same number of
objects per one-unit redshift bin. Their spectra are a flat white-noise continuum plus a Gaussian for each present
line (intrinsic and instrumental widths added in quadrature) on a grid with constant resolving power.

Outputs (in the results folder):
    synthetic_sample_spectra_snr{Hbeta_snr_min}_{version}.npy    : first row is the wavelength (Angstrom), each following row is one spectrum
    synthetic_sample_catalogue_snr{Hbeta_snr_min}_{version}.txt  : redshift, number of lines and comma-joined lines present, one row per spectrum

All the constants, including the file version, are in synthetic_sample.toml (or in the configuration file given as the first argument).
"""

import sys
from pathlib import Path

import numpy as np
import pyneb as pn
import lime

from specsy.models.extinction import flambda_calc
from specsy.models.fluxes_line import FLUX_EQUATION_DICT, DEFAULT_PARTICLE_EQUATIONS_KEYS
from lime.fitting.formulae import c_KMpS


def emissivity(label, particle, rest_wave, temp, den):
    """PyNeb emissivity of one line for arrays of temperature and density"""
    if label in lines_cfg['pyneb_levels']:
        lev_i, lev_j = lines_cfg['pyneb_levels'][label]
        return atoms[particle].getEmissivity(temp, den, lev_i=lev_i, lev_j=lev_j, product=False)
    pyneb_wave = lines_cfg['pyneb_wave'].get(label, round(rest_wave))
    return atoms[particle].getEmissivity(temp, den, wave=pyneb_wave, product=False)


def draw_above(draw, minimum, n):
    """Draw n values with the function draw(size), redrawing those below minimum"""
    values = draw(n)
    below = values < minimum
    while below.any():
        values[below] = draw(below.sum())
        below = values < minimum
    return values


def draw_log_uniform(low, high, n):
    """Values uniformly distributed in log10 between low and high"""
    return np.power(10, rng.uniform(np.log10(low), np.log10(high), n))


def draw_objects(n):
    """Physical properties of n objects. Abundances are given in the units of each flux equation"""
    z = rng.uniform(*sample['z_bins'], n)

    # Hbeta flux from its peak S/N, so the line is above the detection threshold at every redshift
    Hbeta_sigma = ref_wave * (1 + z) * sigma_vel / c_KMpS
    Hbeta_amp = draw_log_uniform(phys['Hbeta_snr_min'], phys['Hbeta_snr_max'], n) * inst['continuum']['std']

    objs = {'z': z,
            'temp': draw_above(lambda m: rng.normal(phys['temp']['mean'], phys['temp']['std'], m),
                               phys['temp']['min'], n),
            'den': draw_above(lambda m: np.abs(rng.normal(0, phys['den']['std'], m)), phys['den']['min'], n),
            'cHbeta': np.abs(rng.normal(0, phys['cHbeta']['std'], n)),
            'Hbeta_flux': Hbeta_amp * Hbeta_sigma * np.sqrt(2 * np.pi)}

    # Ionic abundances: hydrogen is the reference (not used by its equation), helium as log10(He+/H+) and the
    # metals as 12 + log(X/H) = solar + log10(fraction)
    abund = {'H1': np.zeros(n), 'He1': np.log10(rng.uniform(*phys['He1'], n))}
    for ion, solar in phys['abund_solar'].items():
        abund[ion] = solar + np.log10(draw_log_uniform(*phys['abund_fraction'], n))
    objs['abund'] = abund

    return objs


def flux_calculation(objs):
    """Arrays (n_objects, n_lines) with the observed wavelength, sigma (A), amplitude and the present lines"""
    n = objs['z'].size
    Hbeta_emis = H1_atom.getEmissivity(objs['temp'], objs['den'], wave=round(ref_wave), product=False)

    # Fluxes relative to Hbeta in log scale from the SpecSy equations, then in absolute linear scale
    log_ratio = np.empty((n, labels.size))
    for i, (label, particle) in enumerate(zip(labels, particles)):
        emis = np.log10(emissivity(label, particle, wave_rest[i], objs['temp'], objs['den']) / Hbeta_emis)
        log_ratio[:, i] = flux_equations[i](objs['abund'][particle], emis, f_lambda[i], objs['cHbeta'])
    flux = objs['Hbeta_flux'][:, None] * np.power(10, log_ratio)

    # Redshifted Gaussian profile: sigma in Angstrom and peak amplitude from the integrated flux
    wave_obs = wave_rest[None, :] * (1 + objs['z'][:, None])
    sigma_ang = wave_obs * sigma_vel / c_KMpS
    amp = flux / (sigma_ang * np.sqrt(2 * np.pi))

    # Present lines: inside the observed range and with S/N = amplitude / continuum sigma above the threshold
    in_range = (wave_obs >= w_min) & (wave_obs <= w_max)
    snr = amp / inst['continuum']['std']
    present = in_range & (snr >= phys['Hbeta_snr_min'])

    return wave_obs, sigma_ang, amp, present


# ---------------------------------------------------------------------------------------------------------------------
# 1. Script settings
# ---------------------------------------------------------------------------------------------------------------------

# Declare the inputs
script_path = Path(__file__).parent
cfg_pname = Path(sys.argv[1]) if len(sys.argv) > 1 else script_path / 'synthetic_sample.toml'

# Load configuration
cfg = lime.load_cfg(cfg_pname)

# Declare the outputs
results_folder = script_path / 'results'
results_folder.mkdir(exist_ok=True)

sample_label = f"snr{cfg['physics']['Hbeta_snr_min']:g}_{cfg['output']['version']}"  # Minimum S/N and version
spectra_path = results_folder / f'synthetic_sample_spectra_{sample_label}.npy'
catalogue_path = results_folder / f'synthetic_sample_catalogue_{sample_label}.txt'

# Configuration settings
sample, lines_cfg, phys, inst = cfg['sample'], cfg['lines'], cfg['physics'], cfg['instrument']
rng = np.random.default_rng(sample['seed'])

# ---------------------------------------------------------------------------------------------------------------------
# 2. Spectra global parameters
# ---------------------------------------------------------------------------------------------------------------------

# Constant d(lambda)/lambda = 1 / (R * pix_per_res) means the pixels are evenly spaced in log(lambda)
w_min, w_max = inst['wave_range']
n_pix = int(np.ceil(np.log(w_max / w_min) * inst['R'] * inst['pix_per_res'])) + 1
wave = np.geomspace(w_min, w_max, n_pix)

# Gaussian sigma of the lines: intrinsic velocity dispersion and instrumental resolution (FWHM = c / R) in quadrature
sigma_inst = c_KMpS / (2 * np.sqrt(2 * np.log(2)) * inst['R'])
sigma_vel = np.hypot(inst['sigma_vel'], sigma_inst)

print(f'Wavelength grid: {n_pix} pixels from {w_min:.0f} to {w_max:.0f} A (R = {inst["R"]})')
print(f'Line sigma: {inst["sigma_vel"]:.0f} km/s intrinsic, {sigma_inst:.0f} km/s instrumental, '
      f'{sigma_vel:.0f} km/s total')

# ---------------------------------------------------------------------------------------------------------------------
# 4. Emission properties
# ---------------------------------------------------------------------------------------------------------------------

lines_df = lime.lines_frame(line_list=lines_cfg['list'])
labels = lines_df.index.to_numpy()
wave_rest = lines_df['wavelength'].to_numpy()
particles = lines_df['particle'].to_numpy()
ref_wave = lines_df.loc[lines_cfg['ref_line'], 'wavelength']

# Extinction curve normalized at Hbeta: f_lambda(Hbeta) = 0
f_lambda = flambda_calc(wave_rest, R_V=phys['extinction']['R_V'], law=phys['extinction']['law'], norm_wave=ref_wave)

# Flux equation for each line: hydrogen, helium or metals
flux_equations = [FLUX_EQUATION_DICT[DEFAULT_PARTICLE_EQUATIONS_KEYS.get(p, 'metals')] for p in particles]

# PyNeb atoms: recombination atoms for H and He, collisional atoms for the metals
atoms = {}
for particle, trans in zip(particles, lines_df['trans']):
    element, ion = particle[:-1], int(particle[-1])
    atoms[particle] = pn.RecAtom(element, ion) if trans == 'rec' else pn.Atom(element, ion)
H1_atom = pn.RecAtom('H', 1)


# ---------------------------------------------------------------------------------------------------------------------
# 5. Spectra fluxes generation
# ---------------------------------------------------------------------------------------------------------------------

z_edges = np.arange(sample['z_bins'][0], sample['z_bins'][1] + 1)
n_bins = z_edges.size - 1
n_target = sample['n_per_bin']

n_drawn_bin, n_valid_bin, n_kept_bin = np.zeros(n_bins, int), np.zeros(n_bins, int), np.zeros(n_bins, int)
kept = {'z': [], 'wave_obs': [], 'sigma_ang': [], 'amp': [], 'present': []}
n_drawn = 0

# Run several batches until we generate enough valid objects for each redshift bin. 
print(f'\nDrawing objects until each of the {n_bins} redshift bins has {n_target} valid objects '
      f'(maximum {sample["max_objects"]} objects)')
while n_kept_bin.min() < n_target and n_drawn < sample['max_objects']:

    objs = draw_objects(sample['batch_size'])
    wave_obs, sigma_ang, amp, present = flux_calculation(objs)
    valid = present.sum(axis=1) >= lines_cfg['min_lines']
    n_drawn += sample['batch_size']

    # Keep the valid objects that each bin still needs
    z_bin = np.digitize(objs['z'], z_edges) - 1
    for b in range(n_bins):
        in_bin = z_bin == b
        n_drawn_bin[b] += in_bin.sum()
        n_valid_bin[b] += (valid & in_bin).sum()
        idcs = np.flatnonzero(valid & in_bin)[:n_target - n_kept_bin[b]]
        n_kept_bin[b] += idcs.size
        kept['z'].append(objs['z'][idcs])
        kept['wave_obs'].append(wave_obs[idcs])
        kept['sigma_ang'].append(sigma_ang[idcs])
        kept['amp'].append(amp[idcs])
        kept['present'].append(present[idcs])

    print(f'- {n_drawn:>9} drawn, kept per bin: {n_kept_bin.tolist()}')

# Join the batches and sort the objects by redshift
kept = {key: np.concatenate(value) for key, value in kept.items()}
order = np.argsort(kept['z'])
kept = {key: value[order] for key, value in kept.items()}
n_obj = kept['z'].size

# Summary
print(f'\n{"z bin":>10} {"drawn":>9} {"valid":>8} {"valid %":>8} {"kept":>6}')
for b in range(n_bins):
    print(f'{f"[{z_edges[b]}, {z_edges[b + 1]})":>10} {n_drawn_bin[b]:>9} {n_valid_bin[b]:>8} '
          f'{100 * n_valid_bin[b] / max(n_drawn_bin[b], 1):>8.2f} {n_kept_bin[b]:>6}')
    if n_kept_bin[b] < n_target:
        print(f'{"":>10} WARNING: only {n_kept_bin[b]} of {n_target} objects after {n_drawn} draws')

print('\nFraction of the kept objects with each line present:')
for label, frac in zip(labels, kept['present'].mean(axis=0)):
    print(f'  {label:<12} {frac:.3f}')


# ---------------------------------------------------------------------------------------------------------------------
# 7. Compute the spectra assuming a continuum shape and the a lines Gaussian profiles
# ---------------------------------------------------------------------------------------------------------------------
spectra = rng.normal(inst['continuum']['mean'], inst['continuum']['std'], (n_obj, n_pix))
for i in range(labels.size):
    amp_i = np.where(kept['present'][:, i], kept['amp'][:, i], 0.0)
    x = (wave[None, :] - kept['wave_obs'][:, i, None]) / kept['sigma_ang'][:, i, None]
    spectra += amp_i[:, None] * np.exp(-0.5 * x ** 2)


# ---------------------------------------------------------------------------------------------------------------------
# 8. Save the results
# ---------------------------------------------------------------------------------------------------------------------
np.save(spectra_path, np.vstack([wave, spectra]))

with open(catalogue_path, 'w') as f:
    f.write('# redshift n_lines lines\n')
    for z, present in zip(kept['z'], kept['present']):
        f.write(f'{z:.6f} {present.sum()} {",".join(labels[present])}\n')

print(f'\n{n_obj} spectra saved to {spectra_path} (shape {n_obj + 1} x {n_pix}, first row is the wavelength)')
print(f'Catalogue saved to {catalogue_path}')
