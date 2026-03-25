# Dental STL Segmentation — Full Build Plan

> **Project goal** : Accept a raw mouth scan STL file, segment it into two clean STL files — `Teeth.stl` and `Gum.stl` — using pure geometry processing (no deep learning). Expose this as a web app with a FastAPI backend and a React frontend.
>
> **Runtime target** : CPU only. No GPU required.
>
> **Stack** : Python 3.11+, FastAPI, trimesh, numpy, scipy, open3d, React (Vite), Three.js

---

## Project structure

Create this folder structure before starting:

```
dental-segmentation/
├── backend/
│   ├── main.py
│   ├── segmentation/
│   │   ├── __init__.py
│   │   ├── loader.py
│   │   ├── preprocessor.py
│   │   ├── features.py
│   │   ├── boundary.py
│   │   ├── segmenter.py
│   │   └── exporter.py
│   ├── requirements.txt
│   └── tests/
│       ├── test_loader.py
│       ├── test_features.py
│       └── test_segmenter.py
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── components/
│   │   │   ├── UploadZone.jsx
│   │   │   ├── Viewer3D.jsx
│   │   │   └── ResultPanel.jsx
│   │   └── main.jsx
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
└── README.md
```

---

## Phase 1 — Backend foundation & STL loading

### Goal

Set up the Python project, install dependencies, and write a reliable STL loader that handles real-world messy scan files.

### Dependencies

Create `backend/requirements.txt`:

```
fastapi==0.111.0
uvicorn[standard]==0.29.0
python-multipart==0.0.9
trimesh==4.3.2
numpy==1.26.4
scipy==1.13.0
open3d==0.18.0
```

Install with:

```bash
pip install -r requirements.txt
```

### Task 1.1 — STL loader (`backend/segmentation/loader.py`)

Write a function `load_stl(filepath: str) -> trimesh.Trimesh` that:

* Loads the STL file using `trimesh.load(filepath, force='mesh')`
* Validates the mesh is not empty (raises `ValueError` if `mesh.is_empty`)
* Merges duplicate vertices using `mesh.merge_vertices()`
* Removes degenerate (zero-area) faces using `mesh.remove_degenerate_faces()`
* Removes duplicate faces using `mesh.remove_duplicate_faces()`
* Logs the vertex count, face count, and whether the mesh is watertight
* Returns the cleaned `trimesh.Trimesh` object

### Task 1.2 — Basic FastAPI skeleton (`backend/main.py`)

Create a FastAPI app with:

* A `POST /segment` endpoint that accepts a multipart file upload (STL file)
* Saves the uploaded file to a temp directory using `tempfile.mkdtemp()`
* Calls `load_stl()` and returns a JSON response with `{ "vertices": int, "faces": int, "watertight": bool }` as a health check (actual segmentation added in Phase 3)
* A `GET /health` endpoint returning `{ "status": "ok" }`
* CORS middleware enabled for `http://localhost:5173` (Vite dev server)

### Task 1.3 — Tests (`backend/tests/test_loader.py`)

Write tests using `pytest`:

* Test that a valid STL loads without error and returns a Trimesh object
* Test that an empty/corrupt file raises a `ValueError`
* Test that the returned mesh has no duplicate vertices after loading

### Milestone check

Running `uvicorn main:app --reload` from the `backend/` directory should start the server. `POST /segment` with a real STL file should return vertex and face counts.

---

## Phase 2 — Geometric feature extraction

### Goal

For every vertex in the mesh, compute the geometric features that will be used to distinguish teeth from gum tissue. This is the analytical core of the project.

### Background (read before coding)

* **Mean curvature** : measures how curved a surface is at a point. High positive mean curvature = convex ridge (tooth crown edge). Near-zero = flat tooth surface. Negative = concave (gum sulcus/valley).
* **Gaussian curvature** : measures whether a point is saddle-shaped, bowl-shaped, or flat. Useful for finding sharp geometric transitions.
* **Vertex normals** : the direction each surface patch faces. Tooth faces mostly point upward/outward. Gum tissue normals are more varied and inward-leaning.
* **Height (Z-value)** : in a dental scan the Z axis typically corresponds to the occlusal direction. Teeth protrude higher than surrounding gum tissue.

### Task 2.1 — Curvature computation (`backend/segmentation/features.py`)

Write a function `compute_curvature(mesh: trimesh.Trimesh) -> dict` that returns:

```python
{
    "mean_curvature": np.ndarray,      # shape (N,) — one value per vertex
    "gaussian_curvature": np.ndarray,  # shape (N,)
    "vertex_normals": np.ndarray,      # shape (N, 3)
    "z_height": np.ndarray,            # shape (N,) — raw Z coordinate per vertex
    "z_normalized": np.ndarray         # shape (N,) — Z normalized to [0, 1]
}
```

Implementation notes:

* Use `trimesh.curvature.discrete_mean_curvature_measure(mesh, mesh.vertices, radius)` where `radius = mesh.scale * 0.01` (1% of mesh bounding box diagonal)
* Use `trimesh.curvature.discrete_gaussian_curvature_measure(mesh, mesh.vertices, radius)` with same radius
* Normalize all curvature arrays using `(arr - arr.mean()) / arr.std()` (z-score normalization) so values are comparable across different scan sizes
* Z-height: extract `mesh.vertices[:, 2]`, normalize to [0, 1] using min-max scaling
* Vertex normals: use `mesh.vertex_normals` (trimesh computes these automatically)

### Task 2.2 — Feature visualization helper (`backend/segmentation/features.py`)

Write a function `colorize_by_feature(mesh: trimesh.Trimesh, feature_array: np.ndarray) -> trimesh.Trimesh` that:

* Takes any per-vertex scalar array (e.g. mean curvature)
* Maps values to a red-blue colormap using `matplotlib.cm.RdBu`
* Assigns vertex colors to the mesh
* Returns the colored mesh (useful for debugging — export it as OBJ and open in MeshLab to visually verify features)

### Task 2.3 — Tests (`backend/tests/test_features.py`)

Write tests:

* Test that `compute_curvature` returns arrays with length equal to vertex count
* Test that all returned arrays contain no NaN or Inf values
* Test that `z_normalized` values are all within [0, 1]

### Milestone check

Call `compute_curvature(mesh)` on your sample STL. Export a colorized mesh using `colorize_by_feature`. Open it in MeshLab (free). You should see clearly different curvature patterns on teeth vs gum regions.

---

## Phase 3 — Gingival margin detection

### Goal

Find the boundary curve that separates teeth from gum. This is a ridge of high curvature change — the CEJ (cemento-enamel junction) line.

### Background (read before coding)

The gingival margin is not a crisp line — it is a narrow band of vertices where the surface transitions from tooth (high, convex, low curvature variance) to gum (lower, more concave, high curvature variance). The strategy:

1. Compute a **combined boundary score** per vertex: blend of normalized curvature gradient magnitude and Z-height drop
2. Threshold this score to get a set of **boundary candidate vertices**
3. Clean the candidate set using graph-based neighborhood filtering

### Task 3.1 — Boundary score (`backend/segmentation/boundary.py`)

Write a function `compute_boundary_score(mesh: trimesh.Trimesh, features: dict) -> np.ndarray` that returns a per-vertex score (higher = more likely to be on the boundary):

Steps:

1. Compute the **curvature gradient magnitude** per vertex:
   * Build the vertex adjacency graph using `mesh.vertex_adjacency_graph` (a networkx graph)
   * For each vertex, compute the mean absolute difference between its mean curvature and its neighbors' mean curvatures
   * This is the local curvature gradient — high at boundaries, low on flat surfaces
2. Compute a  **Z-drop score** :
   * For each vertex, compute the mean Z-height of its neighbors
   * Score = absolute difference between vertex Z and mean neighbor Z
   * Normalize to [0, 1]
3. Combine: `boundary_score = 0.6 * curvature_gradient_normalized + 0.4 * z_drop_score`
4. Return the combined score array, normalized to [0, 1]

### Task 3.2 — Boundary vertex extraction (`backend/segmentation/boundary.py`)

Write a function `extract_boundary_vertices(mesh: trimesh.Trimesh, boundary_score: np.ndarray, threshold: float = 0.65) -> np.ndarray` that:

* Returns vertex indices where `boundary_score > threshold`
* Applies a neighborhood vote filter: keep a vertex only if at least 30% of its neighbors are also in the candidate set (removes isolated noise points)
* If the result is empty, lower threshold by 0.05 and retry (up to 3 retries)
* Returns a numpy array of vertex indices

### Task 3.3 — Mesh cutting (`backend/segmentation/boundary.py`)

Write a function `split_mesh_at_boundary(mesh: trimesh.Trimesh, boundary_indices: np.ndarray) -> tuple[set, set]` that:

* Marks boundary vertices as "cut points"
* Performs a flood fill (BFS) starting from the highest-Z vertex (a tooth tip — use `np.argmax(mesh.vertices[:, 2])`) avoiding boundary vertices
* The flooded region = teeth side
* All remaining non-boundary vertices = gum side
* Returns `(teeth_vertex_indices: set, gum_vertex_indices: set)`

BFS implementation note: use `collections.deque`. The adjacency graph from `mesh.vertex_adjacency_graph` gives you the neighbors of each vertex. Do not cross boundary vertices during the flood fill.

---

## Phase 4 — Mesh segmentation & export

### Goal

Convert the two vertex sets into two clean, watertight STL meshes ready for 3D printing.

### Task 4.1 — Submesh extraction (`backend/segmentation/segmenter.py`)

Write a function `extract_submesh(mesh: trimesh.Trimesh, vertex_indices: set) -> trimesh.Trimesh` that:

* Converts vertex indices to face indices: keep a face only if **all 3** of its vertices are in `vertex_indices`
  ```python
  face_mask = np.all(np.isin(mesh.faces, list(vertex_indices)), axis=1)sub_faces = mesh.faces[face_mask]
  ```
* Creates a new `trimesh.Trimesh` from the original vertices and the filtered faces
* Calls `submesh.remove_unreferenced_vertices()` to clean up
* Returns the submesh

### Task 4.2 — Mesh repair (`backend/segmentation/segmenter.py`)

Write a function `repair_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh` that:

* Fills holes using `trimesh.repair.fill_holes(mesh)`
* Fixes winding consistency using `trimesh.repair.fix_winding(mesh)`
* Fixes normals using `trimesh.repair.fix_normals(mesh)`
* Logs whether the mesh is watertight after repair
* Returns the repaired mesh

### Task 4.3 — Full pipeline (`backend/segmentation/segmenter.py`)

Write the main function `segment_stl(input_path: str) -> tuple[trimesh.Trimesh, trimesh.Trimesh]` that orchestrates all previous phases:

```python
def segment_stl(input_path: str) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    # 1. Load
    mesh = load_stl(input_path)
    # 2. Features
    features = compute_curvature(mesh)
    # 3. Boundary score
    boundary_score = compute_boundary_score(mesh, features)
    # 4. Boundary vertices
    boundary_indices = extract_boundary_vertices(mesh, boundary_score)
    # 5. Split
    teeth_verts, gum_verts = split_mesh_at_boundary(mesh, boundary_indices)
    # 6. Extract submeshes
    teeth_mesh = extract_submesh(mesh, teeth_verts)
    gum_mesh = extract_submesh(mesh, gum_verts)
    # 7. Repair
    teeth_mesh = repair_mesh(teeth_mesh)
    gum_mesh = repair_mesh(gum_mesh)
    return teeth_mesh, gum_mesh
```

### Task 4.4 — STL exporter (`backend/segmentation/exporter.py`)

Write a function `export_stl(mesh: trimesh.Trimesh, output_path: str) -> None` that:

* Exports using `mesh.export(output_path)`
* Validates the exported file exists and is > 0 bytes
* Raises `RuntimeError` if export fails

### Task 4.5 — Wire up FastAPI endpoint (`backend/main.py`)

Update the `POST /segment` endpoint to:

1. Save uploaded file to a temp directory
2. Call `segment_stl(input_path)`
3. Export both meshes to the same temp directory as `teeth.stl` and `gum.stl`
4. Return both files as a ZIP archive using `zipfile` from stdlib
5. Set response header `Content-Disposition: attachment; filename=segmented.zip`
6. Use `fastapi.responses.FileResponse` or `StreamingResponse` to stream the ZIP

### Milestone check

Upload your sample STL via curl:

```bash
curl -X POST http://localhost:8000/segment \
  -F "file=@Tag.stl" \
  --output result.zip
```

Unzip and open both STL files in MeshLab. Verify teeth and gum are separated.

---

## Phase 5 — React frontend

### Goal

Build a clean web interface with drag-and-drop upload, real-time 3D preview using Three.js, and download buttons for both output files.

### Setup

```bash
cd frontend
npm create vite@latest . -- --template react
npm install three @react-three/fiber @react-three/drei axios
```

### Task 5.1 — Upload zone (`frontend/src/components/UploadZone.jsx`)

Build a drag-and-drop component that:

* Accepts `.stl` files only (validate by extension)
* Shows a dashed border drop area with "Drop your STL file here" text
* On drop or file select: calls `onFileSelected(file)` prop
* Shows the filename and file size once selected
* Shows a "Segment" button that calls `onSegment()` prop
* Shows a loading spinner while processing (controlled by `isLoading` prop)
* Shows an error message if `error` prop is set

### Task 5.2 — 3D viewer (`frontend/src/components/Viewer3D.jsx`)

Build a Three.js-based STL viewer component that:

* Accepts a `stlUrl` prop (blob URL or endpoint URL)
* Accepts a `color` prop (e.g. `#e8d5b7` for teeth, `#ff9999` for gum)
* Loads STL using `THREE.STLLoader` from `three/examples/jsm/loaders/STLLoader`
* Centers and scales the mesh to fit the canvas automatically
* Adds ambient light + directional light
* Enables orbit controls (rotate, zoom, pan) using `OrbitControls`
* Shows a loading indicator while the STL loads

### Task 5.3 — Result panel (`frontend/src/components/ResultPanel.jsx`)

After segmentation succeeds, show:

* Two side-by-side 3D viewers: one for Teeth.stl (warm white color), one for Gum.stl (soft pink color)
* A label above each viewer: "Teeth" and "Gum"
* A download button below each viewer
* The download buttons extract the individual files from the returned ZIP

### Task 5.4 — Main app (`frontend/src/App.jsx`)

Wire everything together:

1. State: `file`, `isLoading`, `error`, `resultZipBlob`
2. On segment: `POST` to `http://localhost:8000/segment` using `FormData`, set `responseType: 'blob'` in axios
3. On success: store the ZIP blob, extract both STL files using `JSZip` library (`npm install jszip`), create blob URLs for each, pass to `ResultPanel`
4. On error: set `error` state with a user-friendly message

### Milestone check

The full flow should work: drag STL → click Segment → see loading → see two 3D previews side by side → download both files.

---

## Phase 6 — Tuning & hardening

### Goal

The algorithm will not work perfectly on the first try. This phase is about making it robust.

### Task 6.1 — Threshold calibration

The `threshold` parameter in `extract_boundary_vertices` is the most sensitive knob. Add it as a query parameter to the `/segment` endpoint:

```
POST /segment?threshold=0.65
```

Default: `0.65`. Range: `0.4`–`0.85`. This lets you tune without redeploying.

### Task 6.2 — Multi-scan testing

Test the pipeline on at least 3 different STL files:

* If teeth and gum are swapped (BFS seeded wrong side): detect this by checking which submesh has higher mean Z — that should always be teeth. If not, swap.
* If the boundary is too thick (large band removed): lower the threshold
* If the boundary is too thin (meshes still bleed together): raise the threshold or increase the `radius` in curvature computation to `mesh.scale * 0.02`

### Task 6.3 — Performance profiling

Add timing logs to `segment_stl()` for each step using Python's `time.perf_counter()`. A typical scan with 100k–500k faces should complete in under 60 seconds on CPU. If curvature computation is the bottleneck (it usually is), try reducing mesh resolution first using `mesh.simplify_quadric_decimation(face_count=50000)` before feature extraction, then map results back.

### Task 6.4 — Error handling

Add proper error handling throughout:

* If `teeth_mesh` or `gum_mesh` has fewer than 100 faces: return HTTP 422 with message "Segmentation failed — boundary not detected. Try adjusting threshold."
* If processing takes more than 5 minutes: kill the task and return HTTP 504
* Wrap the full `segment_stl()` call in a try/except and return HTTP 500 with the exception message on unexpected errors

---

## Phase 7 — Deployment (optional)

### Goal

Deploy the app so clients can access it without running it locally.

### Backend — Railway or Render

1. Add a `Dockerfile` in `backend/`:

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

2. Push to GitHub
3. Deploy on Railway (recommended — free tier available, no Docker expertise needed)
4. Set env var `PORT=8000`

### Frontend — Vercel

1. In `vite.config.js`, set the API base URL via env variable:

```js
// Use import.meta.env.VITE_API_URL in axios calls
```

2. Add `.env.production` with `VITE_API_URL=https://your-railway-app.up.railway.app`
3. Deploy frontend repo to Vercel — it auto-detects Vite

---

## Quick reference — key library calls

```python
import trimesh
import numpy as np
from scipy import sparse

# Load
mesh = trimesh.load("scan.stl", force="mesh")

# Curvature
radius = mesh.scale * 0.01
mean_curv = trimesh.curvature.discrete_mean_curvature_measure(mesh, mesh.vertices, radius)

# Adjacency graph (networkx)
graph = mesh.vertex_adjacency_graph

# Neighbors of vertex i
neighbors = list(graph.neighbors(i))

# Export
mesh.export("output.stl")

# Fill holes
trimesh.repair.fill_holes(mesh)
```

---

## Notes for the AI code editor

* Implement one phase at a time. Do not skip ahead.
* After each phase, run the milestone check before proceeding.
* The gingival margin detection (Phase 3) is the most likely to need iteration — treat the threshold as a variable, not a constant.
* All file I/O should use `pathlib.Path`, not raw strings.
* All functions should have type hints and a one-line docstring.
* Do not use any deep learning libraries (PyTorch, TensorFlow, ONNX). Pure numpy/scipy/trimesh only.
