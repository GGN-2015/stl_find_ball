# stl_find_ball
find ball structure in a certain .stl model.

## Installation

```bash
pip install stl_find_ball
```

For the VTK viewer used by `check` and `--visualize`, install the visualization extra.

```bash
pip install "stl-find-ball[visualization]"
```

## Usage

```python
from stl_find_ball import locate_sphere_in_stl, vtk_visualization
import json

# input your stl filepath
STL_FILE = "./test_data/Bone-1.new.stl"

# detected_spheres is a list of tuple
# tuple: ((center_x, center_y, center_z), radius, score)
detected_spheres = locate_sphere_in_stl(stl_path=STL_FILE, max_ball_cnt=4)

# visualize the balls with stl model with VTK
vtk_visualization(
    stl_path=STL_FILE, 
    spheres=detected_spheres
)

# Output json form data
detected_spheres = [item[:2] for item in detected_spheres]
with open(STL_FILE[:-4] + ".json", "w") as fp:
    fp.write(json.dumps(detected_spheres, indent=4))
```

## Command-line usage

After installing the package, run the detector on one STL file:

```bash
stl-find-ball ./test_data/Bone-1.new.stl
```

By default, the detector writes `Bone-1.new.blist` beside `Bone-1.new.stl`.
The `.blist` file contains JSON with the center and radius of each sphere.
Use `-o` or `--output` to choose a different path or extension.

```bash
uv sync --extra visualization
uv run stl-find-ball ./test_data/Bone-1.new.stl --output ./balls.json --visualize
```

### Check saved sphere positions

Open an STL model and an existing `.blist` together in the interactive VTK viewer.
After installing the visualization extra, run `stl-find-ball check "model.stl" "markers.blist"`.
From a project checkout, use the following commands.

```bash
uv sync --extra visualization
uv run stl-find-ball check "path/to/model.stl" "path/to/markers.blist"
```

The viewer draws every sphere in red over the translucent mesh. Rotate and zoom
to inspect alignment. The JSON file must contain `[[x, y, z], radius]` entries,
for example `[[[12, -5, 3], 2.5], [[25, 0, 4], 3]]`. Use the same coordinates
and units as the STL. `check` uses the saved values directly, skips detection,
and leaves both files unchanged.

### Exterior markers in CBCT reconstructions

For markers about 10 mm in diameter on a mesh in millimeters, use a **radius**
range of 4–6 mm. The result count is an upper limit. The detector can return
fewer markers if the surface evidence is weak.

```bash
uv run stl-find-ball scan.stl --min-ball-size 4 --max-ball-size 6 --max-ball-count 4 --visualize
```

The detector smooths consistently oriented surface normals on a reproducible
sample of vertices. Closed components use their signed volume. Open scan
components use local radial evidence to resolve a reversed winding when the
surface wraps around a marker. Each vertex votes for centers along its inward
normal at several radii within
the specified range. Only occupied grid cells are stored. Strong peaks are
refined on the full-resolution mesh by downweighting outliers and the marker
attachment. Broad angular coverage and radial normal agreement help reject
ridges and flat patches. A final depth check through each center requires the
fitted shell to be visible from at least one of six axis-aligned directions.

Components are oriented independently, including open scan components when
their geometry provides enough radial evidence. Markers with little exposed
surface or occlusion in all six views can be missed. A wider radius range
searches more scales and can admit unrelated rounded features. The Python API
ranks fits by shell support per unit area, angular coverage and fit residual.
The JSON contains only the center and radius, in that score order.

For the XH scan meshes in the regression set, the marker radius is about
7 mm, so use a range such as `--min-ball-size 6 --max-ball-size 8`. The CBCT
example with markers near 10 mm in diameter uses 4–6 mm.

Use `--max-sample-points 0` to vote with every vertex. Visualization is
optional and can be installed with `pip install "stl-find-ball[visualization]"`.

The detector options and their defaults are:

| Option | Default | Description |
| --- | ---: | --- |
| `--k N` | `20` | Number of neighbors used to smooth surface normals. Must be at least 4. |
| `--dist-tol-ratio RATIO` | `0.05` | Relative tolerance for points around a sphere shell. Must be between 0 and 1. |
| `--merge-ball-tol-ratio RATIO` | `0.2` | Relative center-distance threshold used when merging spheres. |
| `--min-cluster-size N` | `15` | Minimum number of supporting shell vertices. |
| `--max-ball-size RADIUS` | `10.0` | Maximum candidate sphere radius. |
| `--min-ball-size RADIUS` | `1.0` | Minimum candidate sphere radius. |
| `--max-sample-points N` | `200000` | Maximum vertices used for voting. Set to `0` to use all vertices. |
| `--batch-size N` | `4096` | Vertices per normal-smoothing batch. Smaller batches use less temporary memory. |
| `--max-ball-count N` | `8` | Maximum number of detected spheres to return. |
| `--visualize` | Off | Open an interactive VTK visualization after detection. |
| `--quiet` | Off | Suppress progress and status output. |

Use `stl-find-ball --help` to see all options.

Run `python -m unittest discover -s tests -v` for synthetic marker, visibility,
rotation, radius-boundary and CLI tests.

On one 619,320-vertex CBCT STL, with 200,000 votes per scale and 4–6 mm radius
bounds, the detector found all four visually confirmed markers. The run took
5.1 seconds including STL loading and JSON output, excluding imports and
visualization. The process peaked at about 300 MiB of working memory. A
rigidly rotated copy reproduced the four centers within 0.001 mm after
alignment. Absolute center accuracy remains unmeasured for this sample.
