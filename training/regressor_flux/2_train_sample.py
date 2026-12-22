import aspect
import numpy as np
from pathlib import Path

# Configuration
cfg_file = Path(__file__).resolve().parent / '12_pixels_flux.toml'
sample_cfg = aspect.load_cfg(cfg_file)
version = sample_cfg['meta']['version']
norm = sample_cfg['meta']['scale']
algorithm_label = sample_cfg['meta']['algorithm']
output_folder = Path(__file__).resolve().parent / 'results' / 'outputs'
output_folder.mkdir(parents=True, exist_ok=True)

# Read the sample files written by 1_sample.py:
flux_arr = np.loadtxt(output_folder/f'pred_array_{norm}_reference_sample.txt')
data_matrix = np.loadtxt(output_folder/f'data_array_{norm}_reference_sample.txt', delimiter=',')

# Training the sample
label = f'aspect_{norm}_{version}_{algorithm_label}_model'
conf_version = f'{algorithm_label}_{version}'

cfg = sample_cfg[conf_version]
cfg['scale'] = sample_cfg['meta']['scale']
cfg['box_size'] = sample_cfg[f'properties_{version}']['box_pixels']
aspect.trainer.components_trainer(label, data_matrix, flux_arr, cfg, None,
                                  output_folder=output_folder, classification=False)
