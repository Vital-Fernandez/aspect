"""

Generates multiple synthetic samples with different lower limints for the lines SN

"""

import subprocess
import sys
import os
import tomlkit
import numpy as np
import lime
from pathlib import Path
from aspect.io import cfg

# User inputs
snr_values = [3, 5, 7, 10, 15]                  # Minimum S/N of the lines (Hbeta_snr_min in the configuration)
scripts = [
        #    '0_generate_synthetic_sample.py',   # Scripts to run for each S/N value (empty list: only the summary)
        #    '1_plot_synthetic_sample.py', 
        #    '2_detect_synthetic_sample.py',
        #    '3_missed_lines.py'
           ]             

script_folder = Path(__file__).parent
base_config = script_folder/'synthetic_sample.toml'
results_folder = script_folder/'results'
results_folder.mkdir(exist_ok=True)

if len(sys.argv) > 1:
    snr_values = [float(value) for value in sys.argv[1:]]

base_cfg = lime.load_cfg(base_config)
version = base_cfg['output']['version']
model_name = cfg['metadata']['default_model']
tolerance = base_cfg['redshift_key']['tolerance']  # Same tolerance as in 2_detect_synthetic_sample.py
z_edges = np.arange(base_cfg['sample']['z_bins'][0], base_cfg['sample']['z_bins'][1] + 1)

# Run the scripts for each minimum S/N (the plots are not shown)
for snr in snr_values:

    # Copy of the configuration with the new S/N, saved as a record of the run
    config = tomlkit.parse(base_config.read_text())
    config['physics']['Hbeta_snr_min'] = float(snr)
    run_config = results_folder/f'synthetic_sample_config_snr{snr:g}_{version}.toml'
    run_config.write_text(tomlkit.dumps(config))

    for script in scripts:
        print(f'\n=== Minimum S/N {snr:g}: {script} ===', flush=True)
        subprocess.run([sys.executable, script_folder/script, run_config], check=True, cwd=script_folder,
                       env={**os.environ, 'MPLBACKEND': 'Agg'})

# Accuracy: fraction of spectra with the redshift within the tolerance of the true value (failed measurements count
# as wrong), per redshift interval and in total
labels = [f'{low}-{low + 1}' for low in z_edges[:-1]] + ['Total']
tables = {'flux-sum': {}, 'pixel-count': {}}
n_spectra = {}
for snr in snr_values:
    results = np.load(results_folder/f'synthetic_sample_components_snr{snr:g}_{version}_{model_name}.npz')
    z_true = results['z_true']
    n_spectra[snr] = z_true.size

    for technique, z_pred in (('flux-sum', results['z_flux']), ('pixel-count', results['z_pixel'])):
        correct = np.isclose(z_pred, z_true, rtol=tolerance, atol=0)
        bins = [correct[(z_true >= low) & (z_true < low + 1)] for low in z_edges[:-1]]
        tables[technique][snr] = [100 * np.mean(values) if values.size else np.nan for values in bins]
        tables[technique][snr].append(100 * np.mean(correct))

lines = [f'Redshift accuracy (% of spectra within {100 * tolerance:g}% of the true redshift), '
         f'model {model_name}, version {version}']
for technique, rows in tables.items():
    lines += ['', f'{technique}', f'{"Min S/N":>8} {"Spectra":>8}' + ''.join(f'{label:>8}' for label in labels)]
    lines += [f'{snr:>8g} {n_spectra[snr]:>8}' + ''.join(f'{value:>8.1f}' for value in values)
              for snr, values in rows.items()]

summary = '\n'.join(lines)
print(f'\n{summary}')
summary_file = results_folder/f'synthetic_sample_snr_comparison_{version}_{model_name}.txt'
summary_file.write_text(summary + '\n')
print(f'\nSummary saved at {summary_file}')