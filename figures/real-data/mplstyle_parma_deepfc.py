"""
Matplotlib settings for plotting parmigiano style


On import, this module sets up custom matplotlib rcParams, 
and in addition defines a few colors or other useful variables/functions for plotting consistently.

Usage:
    import mplstyle_parma_deepfc as style    # applies custom rcParams settings immediately
    import matplotlib.pyplot as plt          # use normally
    
    plt.plot(..., color=style.fw_color)      # use namespace of predefined colors, etc.
    style.errorbar(...)                      # use patched errorbar() with custom default marker and no connecting line, 
                                             # instead of plt.errorbar (there are no rcParams to set errorbar behavior globally)
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
from functools import partial


# === Useful sizes and defaults ===
font_size = 7.
small_font_size = 6.
col_width = 3. + 3./8.     # PRX column width in inches
default_marker = 'o'       


# === Custom color definitions ===

# Sanzo Wanda's collection 264
sw_pink = '#ffa6d9'
sw_red = '#e81900'
sw_light_green = '#b3d9a3'
sw_dark_green = '#29bdad'

# Okabe and Ito's colorblind-friendly palette  
oi_black = (0., 0., 0.)                        # #000000
oi_orange = (230./255, 159./255, 0.)           # #E69F00
oi_light_blue = (86./255, 180./255, 233./255)  # #56B4E9
oi_green = (0., 158./255, 115./255)            # #009E73
oi_yellow = (240./255, 228./255, 66./255)      # #F0E442
oi_blue = (0., 114./255, 178./255)             # #0072B2  
oi_dark_orange = (213./255, 94./255, 0.)       # #D55E00
oi_purple = (204./255, 121./255, 167./255)     # #CC79A7

# define some gray levels
black = (0.0,0.0,0.0)
darkgray = (0.25, 0.25, 0.25)
midgray = (0.5, 0.5, 0.5)
lightgray = (0.75, 0.75, 0.75)
white = (1.0, 1.0, 1.0)

# for deepfc 
iw_color = darkgray     # infinite width limit   (former: 'tab:red')
fw_color = oi_green     # proportional limit (vanilla theory) (former: 'tab:green')
mc_color = 'black'      # mcmc 


# === Figure size presets ===
figsizes = {
    'two_column':    (2*col_width, col_width),  # gives a two-column fig fitting up to to 4x2 small panels
    'one_column':    (col_width, .5*col_width), # one-column fig fitting two small quadratic panels
    'one_panel' :    (col_width, .7*col_width), # plot with a single panel
    'square_panel' : (col_width, col_width),    # plot with a single quadratic panel
}


# === Modifying rcParams to set overall style (corresponds to loading a .mplstyle file) ===
rc = {
      
    # === Default fig size (inches...)  ===
    'figure.figsize': figsizes['one_panel'], #figsizes['two_column'], 
    
    # === Font sizes ===
    'font.size': font_size,
    'axes.titlesize': font_size,
    'axes.labelsize': font_size,
    'xtick.labelsize': small_font_size,
    'ytick.labelsize': small_font_size,
    
    # === Lines & markers ===
    'lines.linewidth'   : 1.5,
    'lines.markersize'  : 3.5,
    'scatter.marker'    : default_marker,  # note: this does not apply to errorbar() which inherits from lines, where generally we do not want markers.
    'errorbar.capsize'  : 3.5,

    'axes.linewidth'    : 0.6,
    'grid.linewidth'    : 0.6,

    'xtick.direction'   : 'out',
    'xtick.major.size'  : 4,
    'xtick.major.width' : 0.6,
    'xtick.minor.size'  : 2,
    'xtick.minor.width' : 0.4,
    'xtick.minor.visible': False,
    'xtick.top'         : False,

    'ytick.direction'   : 'out',
    'ytick.major.size'  : 4,
    'ytick.major.width' : 0.6,
    'ytick.minor.size'  : 2,
    'ytick.minor.width' : 0.4,
    'ytick.minor.visible': False,
    'ytick.right'       : False,
    
    # === Font & legend ===
    'legend.frameon': False,
    'legend.fontsize': small_font_size,
    
    # === Colors ===
    # Standard cycle: blue, dark_orange, purple, black, orange, light_blue, green, yellow  (names descriptive)
    'axes.prop_cycle' : mpl.cycler('color', ['#0072B2', '#D55E00', '#CC79A7', '#000000', '#E69F00', '#56B4E9', '#009E73', '#F0E442']),

    # Use serif fonts
    # 'font.serif' : 'Times',
    # 'font.family' : 'serif',
    # 'mathtext.fontset' : 'cm', #'stix'
    
    # Use LaTeX for all text formatting  
    # switches from matplotlib internal fonts and math rendering (teX-like) to actual teX - 
    # the fonts set in font.family and mathtext.font no longer matter
    # 'text.usetex' : True,
    # 'text.latex.preamble' : r'\usepackage{amsmath} \usepackage{amssymb}',
    
    # Always save as tight_layout
    'savefig.bbox' : 'tight',
    'savefig.pad_inches' : 0.05,
    
    # increase standard resolution in case .png is used
    'figure.dpi' : 600,
}
mpl.rcParams.update(rc)


# # === monkey‐patch errorbar so that it defaults to marker='o' and no line  (there are no rcParams for errorbar() behavior)
errorbar = partial(plt.errorbar, linestyle='', color='k', marker=default_marker)


# === Utility funcs 

def add_panel_label(ax, label, font_size=font_size):
    """ Sets a bold-font panel label in the upper left of an axis. """
    ax.text(
        -0.23, 1.08, label, transform=ax.transAxes,  # negative x moves it left
        weight='bold', size=font_size, va='bottom', ha='left'
    )
    
def remove_ticks(ax, z=False):
    ''' small function to remove all ticks from a panel '''
    ax.set_yticks([])
    ax.set_xticks([])
    if z:
        ax.set_zticks([])

def example_plot():
    ''' to see the style of your current rcParams style config '''
    import numpy as np
    import matplotlib.pyplot as plt
    for i in range(1,5):
        plt.plot(np.sin(np.linspace(0, 2 * np.pi)) / i, label=f'curve {i}')
    plt.xlabel(r'$\sum \chi \alpha mp\lambda \epsilon$')
    plt.tight_layout()
    plt.legend()
    plt.show()

def example_twocol_plot():
    ''' to see the style of your current rcParams style config '''
    import numpy as np
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(ncols=4, nrows=2, figsize=figsizes['two_column'])
    panel_labels = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']
    for i in range(4):
        ax[0,i].plot(np.sin(np.linspace(0, 2 * np.pi)) / (i+1), label=f'curve {i}')
        ax[1,i].plot(np.sin(np.linspace(0, np.pi)) / (i+1), label=f'curve {i}')
        ax[0,i].legend()
        add_panel_label(ax[0,i], panel_labels[i])
        add_panel_label(ax[1,i], panel_labels[2*i+1])
    fig.tight_layout()
    plt.show()
