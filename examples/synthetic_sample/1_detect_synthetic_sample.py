import time
import numpy as np
from pathlib import Path
from aspect.workflow import ComponentsDetector, model_mgr
from aspect.io import cfg

# State the data files
data_folder = Path('/home/vital/Repositories/specsy/examples/synthetic_sample')
spectra_file = data_folder/'synthetic_spectra.npy'
output_file = data_folder/'synthetic_components.npz'

# User inputs
n_cores = 16             # Cores for the machine learning model
n_spectra = 2000        # Number of spectra to treat (None for all the spectra)
memory = 3              # Maximum memory (GB) per batch of spectra
chunk_rows = 2000       # Box rows per prediction call, each one expands into 100 Monte-Carlo rows (None: no chunks)
dtype = np.float64      # Float type of the Monte-Carlo cube (np.float32 for less memory)
seed = 42               # Seed for the random selection of spectra
sigma_noise = 1.0       # Continuum standard deviation of the synthetic sample (see synthetic_sample.toml)

script_time = time.time()

# Load the matrix: first row is the wavelength, the following rows are the spectra
data = np.load(spectra_file)
wave_arr, flux_matrix = data[0], data[1:]
print(f'\nInput file: {spectra_file.name} with {flux_matrix.shape[0]} spectra of {flux_matrix.shape[1]} pixels')

# Random selection of spectra (sorted to preserve the redshift order of the sample)
if n_spectra is not None:
    rng = np.random.default_rng(seed)
    idcs_spec = np.sort(rng.choice(flux_matrix.shape[0], size=n_spectra, replace=False))
    flux_matrix = flux_matrix[idcs_spec]
else:
    idcs_spec = np.arange(flux_matrix.shape[0])

# Set the number of cores in the default model (this resets the model parameters, so set them afterwards)
model_mgr.reload_model(n_jobs=n_cores)
model_mgr.chunk_rows = chunk_rows
model_mgr.dtype = dtype

# Run the detection on all the spectra (the detector prints the time per batch)
detector = ComponentsDetector()
detector.detect(flux_matrix, sigma_noise, memory=memory)
print(f'Script time (selection, detection): {time.time() - script_time:.1f} s')

# Summary of the components detected
print('\nPixels per component:')
for number, count in zip(*np.unique(detector.pred_arr, return_counts=True)):
    name = cfg['number_shape'][number]
    print(f'- {name:<12} ({number:>2}): {count:>9} ({100 * count / detector.pred_arr.size:.2f}%)')

# Save the results
np.savez(output_file, idcs_spec=idcs_spec, wave=wave_arr, pred_arr=detector.pred_arr, conf_arr=detector.conf_arr)
print(f'\nResults saved at {output_file}')
