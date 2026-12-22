import aspect
import numpy as np
from pathlib import Path

# Configuration
cfg_file = Path(__file__).resolve().parent / '12_pixels.toml'
sample_cfg = aspect.load_cfg(cfg_file)
version = sample_cfg['meta']['version']
norm = sample_cfg['meta']['scale']
algorithm_label = sample_cfg['meta']['algorithm']
output_folder = Path(__file__).resolve().parent / 'results' / 'outputs'
output_folder.mkdir(parents=True, exist_ok=True)

# Read the sample files:
category_path = output_folder/f'pred_array_{norm}_{version}.txt'
category_arr = np.loadtxt(category_path, dtype=str)

data_matrix_path = output_folder/f'data_array_{norm}_{version}.txt'
data_matrix = np.loadtxt(data_matrix_path, delimiter=',')

# Training the sample
label = f'aspect_{norm}_{version}_{algorithm_label}_model'
conf_version = f'{algorithm_label}_{version}'

cfg = sample_cfg[conf_version]
cfg['scale'] = sample_cfg['meta']['scale']
cfg['box_size'] = sample_cfg[f'properties_{version}']['box_pixels']
aspect.trainer.components_trainer(label, data_matrix, category_arr, cfg, None, output_folder=output_folder)
