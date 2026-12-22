from pathlib import Path
from aspect import decision_matrix_plot

fig_folder = Path(__file__).parent/'results' # Figures are saved here
fig_folder.mkdir(exist_ok=True)
categories = ['white-noise', 'continuum', 'cosmic-ray', 'emission', 'doublet-em', 'doublet-abs', 'dead-pixel', 'absorption']

conf_plot = {"figure.dpi": 300,
            "figure.]figsize": [5, 5],
            "axes.titlesize": 30,
            "axes.labelsize": 30,
            "legend.fontsize": 7,
            "xtick.labelsize": 18,
            "ytick.labelsize": 18,
            "font.size": 5}

decision_matrix_plot('choice',
                     fig_folder/"decision_matrix_plot_dark.png",
                     categories=categories,
                     exclude_diagonal=True, show_categories=False,
                     cfg_fig=conf_plot)

decision_matrix_plot('time',
                     fig_folder/"time_matrix_plot_dark.png",
                     categories=categories,
                     exclude_diagonal=True, show_categories=False,
                     cfg_fig=conf_plot)