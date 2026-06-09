"""
 NAME: Mayura Zadane   DATE: 05/31/2026

display_results.py  —  CBIR Result Visualiser

Calls one of the C++ programs, parses its terminal output, and displays
the results as an image grid using matplotlib.

Supports two visual layouts:
  standard  (default) — one row: target image + top-N matches
  compare             — two rows: DNN results on top, classic results below
                        Used for Task 6 (pass --mode compare or --feature compare)

"""

import argparse
import subprocess
import os
import sys
import matplotlib.pyplot as plt
import matplotlib.image as mpimg


# Build the C++ command

def build_command(args):
    """Return the subprocess command list for the chosen mode."""

    exe = args.exe   # default: ./build/cbir

    # cbir_query mode: pre-computed CSV supplied, not DNN mode
    if args.csv and args.feature != "dnn":
        # ./cbir_query <target> <csv> <feature> <metric> <N>
        return [exe, args.target, args.csv, args.feature, args.metric,
                str(args.n)]

    if args.feature == "compare":
        # Task 6: ./cbir <target> <dir> compare <classic_feat> <N> <dnn_csv>
        if not args.dnn_csv:
            sys.exit("Task 6 (compare) requires --dnn_csv")
        return [exe, args.target, args.dir,
                "compare", args.metric, str(args.n), args.dnn_csv]

    if args.feature == "benchmark":
        # Extension 1 benchmark: ./cbir <target> <dir> benchmark - <N>
        return [exe, args.target, args.dir, "benchmark", "-", str(args.n)]

    if args.feature == "dnn":
        # Task 5: ./cbir <target> <dir> dnn cosine <N> <dnn_csv>
        if not args.dnn_csv:
            sys.exit("DNN feature requires --dnn_csv")
        return [exe, args.target, args.dir, "dnn", "cosine",
                str(args.n), args.dnn_csv]

    # Standard query: ./cbir <target> <dir> <feature> <metric> <N>
    if not args.dir:
        sys.exit("--dir is required for standard queries")
    return [exe, args.target, args.dir, args.feature, args.metric, str(args.n)]


# Parse match lines from C++ stdout
def parse_standard_matches(output):
    paths = []
    for line in output.split('\n'):
        line = line.strip()
        if line and line[0].isdigit() and '. ' in line:
            rest = line.split('. ', 1)[1]
            # Handle both 'path  dist=' and 'pathdist=' formats
            if '  dist=' in rest:
                path = rest.split('  dist=')[0].strip()
            elif ' dist=' in rest:
                path = rest.split(' dist=')[0].strip()
            elif 'dist=' in rest:
                path = rest.split('dist=')[0].strip()
            else:
                path = rest.strip()
            paths.append(path)
    return paths


def parse_compare_matches(output):
    """
    Parses the tagged blocks that cbir.cpp emits in compare mode:
    Returns (dnn_paths, classic_paths).
    """
    dnn_paths, cls_paths = [], []
    mode = None
    for line in output.split('\n'):
        line = line.strip()
        if   line == '=== DNN_MATCHES ===':     mode = 'dnn'
        elif line == '=== CLASSIC_MATCHES ===': mode = 'cls'
        elif line == '=== END_MATCHES ===':     mode = None
        elif line and mode == 'dnn':  dnn_paths.append(line)
        elif line and mode == 'cls':  cls_paths.append(line)
    return dnn_paths, cls_paths


# Image loading helper
def load_img(path):
    try:
        # Try the path as-is first
        if os.path.isfile(path):
            return mpimg.imread(path)
        # Try relative to the project root (script is in scripts/, so go up one level)
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        abs_path = os.path.join(project_root, path)
        if os.path.isfile(abs_path):
            return mpimg.imread(abs_path)
        # Try replacing backslashes with forward slashes (Windows path issue)
        abs_path_fwd = abs_path.replace("\\", "/")
        if os.path.isfile(abs_path_fwd):
            return mpimg.imread(abs_path_fwd)
        return None
    except Exception:
        return None


# Display: single-row standard layout
def show_standard(target_path, match_paths, feature, metric, n, save_name):
    """Target + N matches in one row."""
    total = 1 + len(match_paths)
    fig, axes = plt.subplots(1, total, figsize=(3.8 * total, 4.2))
    fig.patch.set_facecolor('black')
    if total == 1:
        axes = [axes]

    def draw(ax, path, title, border_color):
        img = load_img(path)
        ax.set_facecolo('#1a1a2e')
        if img is not None:
            ax.imshow(img)
        else:
            ax.text(0.5, 0.5, 'Not found', ha='center', va='center',
                    transform=ax.transAxes, color='gray', fontsize=9)
        ax.set_title(title, color='white', fontsize=9, pad=3)
        for sp in ax.spines.values():
            sp.set_edgecolor(border_color)
            sp.set_linewidth(2)
        ax.set_xticks([]); ax.set_yticks([])

    draw(axes[0], target_path,
         f"TARGET\n{os.path.basename(target_path)}", 'yellow')

    for i, path in enumerate(match_paths[:n]):
        draw(axes[i + 1], path,
             f"Match {i+1}\n{os.path.basename(path)}",'green')

    plt.suptitle(f"Feature: {feature}   Metric: {metric}",
                 color='white', fontsize=12, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(save_name, dpi=150, bbox_inches='tight',
                facecolor='blue')
    print(f"Saved: {save_name}")
    plt.show()


# Display: two-row compare layout (Task 6) 
def show_compare(target_path, dnn_paths, cls_paths, classic_name, n, save_name):
    """Two rows: DNN top, Classic bottom — used for Task 6."""
    cols = 1 + n
    fig, axes = plt.subplots(2, cols, figsize=(3.5 * cols, 7))
    fig.patch.set_facecolor('blue')

    def draw(ax, path, title, border_color):
        img = load_img(path)
        ax.set_facecolor('blue')
        if img is not None:
            ax.imshow(img)
        else:
            ax.text(0.5, 0.5, 'Not found', ha='center', va='center',
                    transform=ax.transAxes, color='gray')
        ax.set_title(title, color='white', fontsize=8, pad=3)
        for sp in ax.spines.values():
            sp.set_edgecolor(border_color)
            sp.set_linewidth(2)
        ax.set_xticks([]); ax.set_yticks([])

    tb = os.path.basename(target_path)

    # Row 0 — DNN results
    draw(axes[0][0], target_path, f"TARGET\n{tb}", 'yellow')
    for i, p in enumerate(dnn_paths[:n]):
        draw(axes[0][i + 1], p, f"DNN #{i+1}\n{os.path.basename(p)}", '#4CAF50')

    # Row 1 — Classic results
    draw(axes[1][0], target_path, f"TARGET\n{tb}", 'yellow')
    for i, p in enumerate(cls_paths[:n]):
        draw(axes[1][i + 1], p,
             f"Classic #{i+1}\n{os.path.basename(p)}", 'purple')

    # Row labels on the left margin
    fig.text(0.01, 0.75, 'DNN\n(ResNet18\nCosine)',
             ha='left', va='center', fontsize=11,
             color='green', fontweight='bold', rotation=90)
    fig.text(0.01, 0.25, f'Classic\n({classic_name})',
             ha='left', va='center', fontsize=10,
             color='cyan', fontweight='bold', rotation=90)

    plt.suptitle(f"Task 6: DNN vs Classic ({classic_name})\nTarget: {tb}",
                 color='white', fontsize=12, fontweight='bold', y=1.01)
    plt.tight_layout(rect=[0.04, 0, 1, 1])
    plt.savefig(save_name, dpi=150, bbox_inches='tight',
                facecolor='#1a1a2e')
    print(f"Saved: {save_name}")
    plt.show()


#  Main Function
def main():
    ap = argparse.ArgumentParser(
        description="CBIR Result Visualiser — Tasks 1-7, Task 6, Extension 1",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    ap.add_argument('--target',   required=True,
                    help='Full path to the target (query) image')
    ap.add_argument('--dir',      default='',
                    help='Image database directory (not needed for cbir_query)')
    ap.add_argument('--csv',      default='',
                    help='Pre-computed features CSV (uses cbir_query when set)')
    ap.add_argument('--dnn_csv',  default='',
                    help='ResNet18_olym.csv — required for --feature dnn or compare')
    ap.add_argument('--feature',  required=True,
                    help=('Feature type: baseline|rg_hist|rgb_hist|spatial_hist|'
                          'texture_color|dnn|custom|hog_lite|color_moments|'
                          'lbp|combined_adv|compare|benchmark'))
    ap.add_argument('--metric',   default='hist_intersect',
                    help=('Distance metric: ssd|hist_intersect|cosine|combined. '
                          'For compare mode, this is the CLASSIC feature name.'))
    ap.add_argument('--n',        type=int, default=5,
                    help='Number of results to show (default 5)')
    ap.add_argument('--exe',      default='./build/cbir',
                    help='Path to the C++ executable (default: ./build/cbir)')
    ap.add_argument('--mode',     default='standard',
                    choices=['standard', 'compare'],
                    help=('standard = one-row grid (default). '
                          'compare = two-row DNN vs Classic grid (Task 6).'))
    ap.add_argument('--save',     default='',
                    help='Output image filename (default: cbir_<feature>_result.png)')
    args = ap.parse_args()

    # Auto-set compare mode when feature is "compare"
    if args.feature == 'compare':
        args.mode = 'compare'

    # Build and run the C++ command
    cmd = build_command(args)
    print("Command:", ' '.join(cmd), '\n')

    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print("STDERR:", result.stderr, file=sys.stderr)
        sys.exit(1)

    output = result.stdout

    # Benchmark mode — output is already in the terminal; no image display
    if args.feature == 'benchmark':
        print("Benchmark output printed above. No image grid for benchmark mode.")
        return

    # Output image filename
    save_name = args.save or f"cbir_{args.feature}_result.png"

    if args.mode == 'compare':
        dnn_paths, cls_paths = parse_compare_matches(output)
        if not dnn_paths:
            sys.exit("Could not parse DNN matches. Check the C++ output above.")
        show_compare(args.target, dnn_paths, cls_paths,
                     args.metric, args.n, save_name)
    else:
        match_paths = parse_standard_matches(output)
        if not match_paths:
            sys.exit("No matches parsed. Check the C++ output above.")
        print(f"Parsed {len(match_paths)} match paths.")
        show_standard(args.target, match_paths,
                      args.feature, args.metric, args.n, save_name)


if __name__ == '__main__':
    main()