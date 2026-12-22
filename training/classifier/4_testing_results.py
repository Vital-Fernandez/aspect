import tomllib
import numpy as np
import lime
import aspect
from pathlib import Path

# Configuration
cfg_file = Path(__file__).resolve().parent / '12_pixels.toml'
sample_cfg = aspect.load_cfg(cfg_file)
version = sample_cfg['meta']['version']
norm = sample_cfg['meta']['scale']
algorithm_label = sample_cfg['meta']['algorithm']

results_folder = Path(__file__).resolve().parent / 'results'
input_folder = results_folder / 'inputs'
output_folder = results_folder / 'outputs'
model_label = f'aspect_{norm}_{version}_{algorithm_label}_model'
model_address = output_folder / f'{model_label}.joblib'

print(f'\nModel: {model_address}')

# Observed spectra (LiMe text files)
observations = ['Izw18_isis', 'SHOC579_sdss', 'ceers1027_nirspec']
plot_spectra = True

# Synthetic sample
synthetic_version = 'v6'
chunk_rows, seed, memory = 500, 42, 2.7

# Redshift key configuration
ref_lines = ['H1_1216A', 'H1_4340A', 'H1_4861A', 'O3_4959A', 'O3_5007A', 'H1_6563A', 'S3_9530A',
             'He1_10832A', 'H1_12822A', 'H1_18756A', 'H1_26259A']
ref_waves = np.array([1215.67, 4340.396, 4861.25, 4958.835, 5006.77, 6562.7, 9530.4, 10832.057, 12821.59, 18756.13,
                      26258.67]) 
zkey_conf = dict(z_min=0.1, z_max=15, delta_z=0.005, band_vsigma=140, map_band_R={250: ['H1_4861A', 'O3_4959A']},
                 tolerance=0.05)

# Load the new model on lime
aspect.model_mgr.reload_model(model_address)

for name in observations:

    # Read the LiMe text file: column names in the first line, metadata in the footer
    with open(input_folder / f'{name}_components.txt') as f:
        lines = f.read().splitlines()
    columns = lines[0].lstrip('# ').split()
    footer = dict(line.lstrip('# ').split(':', 1) for line in lines[1:] if line.startswith('#'))
    data = np.genfromtxt([line for line in lines[1:] if not line.startswith('#')])
    data = {column: data[:, i] for i, column in enumerate(columns)}
    pixel_mask = data['pixel_mask'].astype(bool) if 'pixel_mask' in data else None

    # Create the spectrum and detect its components
    spec = lime.Spectrum(data['wave'], data['flux'], data['err_flux'], redshift=float(footer['redshift']),
                         norm_flux=float(footer['norm_flux']), pixel_mask=pixel_mask, id_label=name)
    np.random.seed(seed)
    spec.infer.components()

    if plot_spectra:
        spec.plot.spectrum(show_components=True, rest_frame=True, title=f'{name} ({model_label})')

# ------------------------------------------ Synthetic sample redshifts ----------------------------------------------

# Read the sample
with open(input_folder / 'synthetic_sample.toml', 'rb') as f:
    synthetic_cfg = tomllib.load(f)
sigma_noise = synthetic_cfg['instrument']['continuum']['std']
spectra = np.load(input_folder / f'synthetic_spectra_{synthetic_version}.npy')
truth = np.load(input_folder / f'synthetic_components_{synthetic_version}.npz')
wave_arr, flux_matrix, z_true = spectra[0], spectra[1:][truth['idcs_spec']], truth['z_true']

# Detect the components with the trained model
aspect.model_mgr.chunk_rows = chunk_rows
np.random.seed(seed)
detector = aspect.ComponentsDetector(model_address)
detector.model_mgr.chunk_rows = chunk_rows
detector.detect(flux_matrix, sigma_noise, memory=memory, verbose=False)

# Measure the redshift
z_flux, z_pixel, z_flag = aspect.redshift_key(wave_arr, flux_matrix, detector.pred_arr, ref_waves,
                                              line_labels=np.array(ref_lines), **zkey_conf)

# Compare with the theoretical redshifts: objects per flag and how many are within 5% of the true value
tolerance_z = 0.05
within_flux = np.abs(z_flux - z_true) / z_true <= tolerance_z
within_pixel = np.abs(z_pixel - z_true) / z_true <= tolerance_z

print(f'\nRedshift measurements ({z_true.size} spectra), objects within {100 * tolerance_z:.0f}% of the true value:')
print(f'{"flag":<6}{"objects":>8}{"z_flux":>8}{"z_pixel":>9}')
for flag in np.unique(z_flag):
    idcs = z_flag == flag
    print(f'{flag:<6}{idcs.sum():>8}{within_flux[idcs].sum():>8}{within_pixel[idcs].sum():>9}')
