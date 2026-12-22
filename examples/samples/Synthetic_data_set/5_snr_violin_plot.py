"""

Violin diagram of the redshift accuracy versus the minimum S/N of the synthetic sample.

"""

import re
import sys
import numpy as np
import lime
from pathlib import Path
from matplotlib import pyplot as plt, rc_context
from aspect.io import cfg

# User inputs
violin_offset = 0.2     # Horizontal separation of each technique from its S/N position
violin_width = 0.35     # Width of each violin


cfg_pname = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent/'synthetic_sample.toml'
sample_cfg = lime.load_cfg(cfg_pname)

version = sample_cfg['output']['version']
model_name = cfg['metadata']['default_model']
tolerance = sample_cfg['redshift_key']['tolerance']
z_edges = np.arange(sample_cfg['sample']['z_bins'][0], sample_cfg['sample']['z_bins'][1] + 1)
results_folder = Path(__file__).parent/'results'
plot_file = results_folder/f'synthetic_sample_accuracy_violin_{version}_{model_name}.png'

# Detection results for each S/N found in the results folder
pattern = re.compile(rf'synthetic_sample_components_snr(.+)_{re.escape(version)}_{re.escape(model_name)}\.npz')
files = {float(match.group(1)): file for file in results_folder.glob('synthetic_sample_components_*.npz')
         if (match := pattern.fullmatch(file.name))}
if not files:
    sys.exit(f'No detection results for version {version} and model {model_name} in {results_folder}')
snr_values = sorted(files)

# Accuracy per redshift interval and in total
techniques = {'Flux-sum': ('z_flux', '#FF7C0A', -violin_offset), 'Pixel-count': ('z_pixel', '#72a7c2', violin_offset)}
accuracy = {name: [] for name in techniques}
total = {name: [] for name in techniques}
n_spectra = {}
for snr in snr_values:
    results = np.load(files[snr])
    z_true = results['z_true']
    n_spectra[snr] = z_true.size
    for name, (key, color, shift) in techniques.items():
        correct = np.isclose(results[key], z_true, rtol=tolerance, atol=0)
        per_bin = [100 * correct[(z_true >= low) & (z_true < low + 1)].mean()
                   for low in z_edges[:-1] if ((z_true >= low) & (z_true < low + 1)).any()]
        accuracy[name].append(np.array(per_bin))
        total[name].append(100 * correct.mean())

conf_plot = {"figure.dpi": 150, "figure.figsize": [10, 6], "axes.titlesize": 14, "axes.labelsize": 13,
             "legend.fontsize": 11, "xtick.labelsize": 12, "ytick.labelsize": 12}

with rc_context(conf_plot):

    fig, ax = plt.subplots()
    for name, (key, color, shift) in techniques.items():

        for i, values in enumerate(accuracy[name]):
            position = i + shift

            # Violin of the accuracy in the redshift intervals (a line if all the intervals have the same value)
            if np.ptp(values) > 1e-6 and values.size > 1:
                body = ax.violinplot(values, positions=[position], widths=violin_width, showextrema=False)['bodies'][0]
                body.set_facecolor(color), body.set_edgecolor(color), body.set_alpha(0.35)
            else:
                ax.plot([position - violin_width / 4, position + violin_width / 4], [values[0]] * 2, color=color,
                        alpha=0.6, lw=2)

            # Redshift interval accuracies and the total accuracy
            jitter = np.random.default_rng(i).uniform(-violin_width / 6, violin_width / 6, values.size)
            ax.scatter(position + jitter, values, s=10, color=color, alpha=0.7, edgecolors='none', zorder=3)
            ax.hlines(total[name][i], position - violin_width / 2, position + violin_width / 2, color=color, lw=2.5,
                      zorder=4)

        ax.scatter([], [], s=60, marker='s', color=color, alpha=0.5, label=f'{name}')
    ax.hlines([], [], [], color='black', lw=2.5, label='Technique mean (all redshifts)')
    ax.scatter([], [], s=20, marker='o', color='black', label='Redshift bin mean')

    ax.set_xticks(range(len(snr_values)), [f'{snr:g}' for snr in snr_values])
    ax.set_xlim(-0.6, len(snr_values) - 0.4)
    ax.set_ylim(max(min(min(v.min() for v in accuracy[name]) for name in techniques) - 5, 0), 102)
    ax.set_xlabel('Minimum line S/N')
    ax.set_ylabel(f'Correct redshifts (%)')
    ax.grid(axis='y', linewidth=0.5, alpha=0.7)
    ax.legend(loc='lower right', framealpha=1)

    plt.tight_layout()
    fig.savefig(plot_file)
    plt.show()

print(f'Plot saved at {plot_file}')
