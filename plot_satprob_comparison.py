
"""
Compare FMDP and IMDP satisfaction probabilities in one figure (AAAI two-column width).

Panels: (a) FMDP lower bound, (b) IMDP lower bound, (c) difference FMDP - IMDP.
Reads the satprob.npz files written by core.pipeline.save_satprob.
"""

import argparse
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import PowerNorm, TwoSlopeNorm
from matplotlib.patches import Rectangle

# AAAI \textwidth is 7.0in; keep text at the paper's ~8pt caption size
FIG_WIDTH = 7.0
FIG_HEIGHT = 2.3

# Same colormap as core/plotting/heatmap.py (seaborn's default 'rocket')
PROB_CMAP = sns.color_palette('rocket', as_cmap=True)
# Reversed for the difference so that zero difference is light
DIFF_CMAP = sns.color_palette('rocket_r', as_cmap=True)
# Fallback if IMDP is higher somewhere
DIV_CMAP = sns.color_palette('vlag', as_cmap=True)

# Colorbar ticks, dense where the power curves stretch the scale
PROB_TICKS = [0, 0.8, 0.85, 0.9, 0.95, 1.0]
DIFF_TICKS = [0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]

INK = '#2b2b2b'
GOAL_COLOR = INK


def set_paper_style():
    mpl.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'Nimbus Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 8,
        'axes.labelsize': 8,
        'axes.titlesize': 9,
        'xtick.labelsize': 7,
        'ytick.labelsize': 7,
        'axes.edgecolor': INK,
        'axes.labelcolor': INK,
        'xtick.color': INK,
        'ytick.color': INK,
        'axes.linewidth': 0.6,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'pdf.fonttype': 42,  # embed TrueType fonts, required by AAAI
        'ps.fonttype': 42,
    })


def load_grid(path):
    # Turn the flat per-cell values into a 2D image over the plot dimensions
    data = np.load(path)
    dim_x = int(data['plot_dimensions'][0])
    dim_y = int(data['plot_dimensions'][1])
    nx = int(data['number_per_dim'][dim_x])
    ny = int(data['number_per_dim'][dim_y])

    grid = np.full((ny, nx), np.nan)
    cell_idx = data['cell_idx']
    satprob = data['satprob']
    for state in range(len(satprob)):
        col = cell_idx[state, dim_x]
        row = cell_idx[state, dim_y]
        grid[row, col] = satprob[state]

    x_min = data['lower_bounds'][:, dim_x].min()
    x_max = data['upper_bounds'][:, dim_x].max()
    y_min = data['lower_bounds'][:, dim_y].min()
    y_max = data['upper_bounds'][:, dim_y].max()
    extent = [x_min, x_max, y_min, y_max]
    return grid, extent


def decorate(ax, extent, goal, x_label, y_label, show_y_label):
    # Goal region outline
    goal_width = goal[2] - goal[0]
    goal_height = goal[3] - goal[1]
    ax.add_patch(Rectangle((goal[0], goal[1]), goal_width, goal_height,
                           fill=False, edgecolor=GOAL_COLOR, linewidth=1.0, linestyle='--'))

    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect('auto')
    ax.set_xlabel(x_label)
    if show_y_label:
        ax.set_ylabel(y_label)
    else:
        ax.tick_params(labelleft=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fmdp', default='satprob_FMDP.npz')
    parser.add_argument('--imdp', default='satprob_IMDP.npz')
    parser.add_argument('--out', default='satprob_comparison')
    parser.add_argument('--x_label', default='Position')
    parser.add_argument('--y_label', default='Velocity')
    # Color = value**gamma; gamma > 1 gives more color range to values near 1
    parser.add_argument('--gamma', type=float, default=8.0)
    # gamma < 1 gives more color range to small differences
    parser.add_argument('--diff_gamma', type=float, default=0.4)
    # Default goal is the DoubleIntegrator benchmark goal [x_lo, y_lo, x_hi, y_hi]
    parser.add_argument('--goal', type=float, nargs=4, default=[-4, -2, 4, 2])
    args = parser.parse_args()

    set_paper_style()

    fmdp_grid, extent = load_grid(args.fmdp)
    imdp_grid, imdp_extent = load_grid(args.imdp)
    if fmdp_grid.shape != imdp_grid.shape or not np.allclose(extent, imdp_extent):
        raise ValueError('FMDP and IMDP files use different partitions.')

    diff_grid = fmdp_grid - imdp_grid
    diff_limit = np.nanmax(np.abs(diff_grid))
    if diff_limit == 0:
        diff_limit = 1e-6

    # Sequential scale if FMDP >= IMDP everywhere (up to float noise), else diverging
    diff_is_nonnegative = np.nanmin(diff_grid) >= -1e-9
    if diff_is_nonnegative:
        diff_cmap = DIFF_CMAP
        diff_norm = PowerNorm(gamma=args.diff_gamma, vmin=0.0, vmax=diff_limit)
    else:
        diff_cmap = DIV_CMAP
        diff_norm = TwoSlopeNorm(vmin=-diff_limit, vcenter=0.0, vmax=diff_limit)

    fig, axes = plt.subplots(1, 3, figsize=(FIG_WIDTH, FIG_HEIGHT),
                             constrained_layout=True)
    image_style = dict(origin='lower', extent=extent, interpolation='nearest', aspect='auto')

    prob_norm = PowerNorm(gamma=args.gamma, vmin=0.0, vmax=1.0)
    im_fmdp = axes[0].imshow(fmdp_grid, cmap=PROB_CMAP, norm=prob_norm, **image_style)
    axes[1].imshow(imdp_grid, cmap=PROB_CMAP, norm=prob_norm, **image_style)
    im_diff = axes[2].imshow(diff_grid, cmap=diff_cmap, norm=diff_norm, **image_style)

    titles = ['(a) fIMDP', '(b) IMDP', '(c) fIMDP $-$ IMDP']
    for i in range(3):
        decorate(axes[i], extent, args.goal, args.x_label, args.y_label,
                 show_y_label=(i == 0))
        axes[i].set_title(titles[i])

    # One shared colorbar for (a)-(b), its own for (c)
    cbar_prob = fig.colorbar(im_fmdp, ax=axes[:2], fraction=0.04, pad=0.02)
    cbar_prob.set_ticks(PROB_TICKS)
    cbar_prob.set_ticklabels([f'{t:g}' for t in PROB_TICKS])
    cbar_prob.set_label('Satisfaction prob.')
    cbar_prob.outline.set_linewidth(0.5)
    cbar_diff = fig.colorbar(im_diff, ax=axes[2], fraction=0.08, pad=0.03)
    if diff_is_nonnegative:
        diff_ticks = [t for t in DIFF_TICKS if t <= diff_limit]
        cbar_diff.set_ticks(diff_ticks)
        cbar_diff.set_ticklabels([f'{t:g}' for t in diff_ticks])
    cbar_diff.set_label('Difference of satisfaction prob.')
    cbar_diff.outline.set_linewidth(0.5)

    fig.savefig(f'{args.out}.pdf', bbox_inches='tight')
    fig.savefig(f'{args.out}.png', dpi=300, bbox_inches='tight')
    print(f'Saved {args.out}.pdf and {args.out}.png')
    print(f'Mean over states: FMDP = {np.nanmean(fmdp_grid):.4f}, IMDP = {np.nanmean(imdp_grid):.4f}')


if __name__ == '__main__':
    main()
