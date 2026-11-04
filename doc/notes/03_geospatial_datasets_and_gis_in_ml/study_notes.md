# Study Notes: Geospatial Vector Data & Spatial Analytics in Machine Learning

- **Topic Folder**: `03_geospatial_datasets_and_gis_in_ml`
- **Related Datasets**: `Project.ML/dataset/src-1/` (Bangladesh Administrative Boundaries)
- **Target Audience**: Data Scientists, Machine Learning Engineers, GIS Analysts

---

## 1. Overview & Objective

Geospatial data adds a physical, geographical dimension (coordinates, boundaries, spatial topology) to machine learning and statistical modeling. The dataset under `Project.ML/dataset/src-1` consists of the official **Administrative Boundaries of Bangladesh** curated by organizations such as OCHA (United Nations Office for the Coordination of Humanitarian Affairs), BBS (Bangladesh Bureau of Statistics), and the Survey of Bangladesh, distributed via the Humanitarian Data Exchange (HDX).

This guide covers:
1. The structural anatomy and file formats present in `src-1` (`GeoJSON`, `ESRI Shapefiles`, `File Geodatabase`, `CSV`).
2. How to view and interact with these spatial layers directly within the IDE (Visual Studio Code / Antigravity IDE) and via web browsers.
3. How to process, manipulate, and query geospatial data using Python (`geopandas`, `shapely`, `pyproj`, `folium`).
4. How administrative boundary data is integrated into Machine Learning workflows (e.g., medical triage, spatial feature engineering, regional risk modeling).

---

## 2. Dataset Anatomy & Hierarchy

Administrative boundaries are organized hierarchically using **Admin Levels (P-codes)**:

| Layer Identifier | Administrative Unit | Approximate Count / Scope | Typical Use Case |
| :--- | :--- | :--- | :--- |
| **`bgd_admin0`** | National Border | 1 polygon (Country perimeter) | National clipping, masking, base boundary |
| **`bgd_admin1`** | Divisions (Bibhag) | 8 divisions (Dhaka, Chittagong, Rajshahi, etc.) | High-level regional aggregation |
| **`bgd_admin2`** | Districts (Zila) | 64 districts | Standard demographic and clinical data joining |
| **`bgd_admin3`** | Sub-districts (Upazila/Thana)| ~495 upazilas | Fine-grained local modeling, clinic triage capture |
| **`bgd_admincapitals`** | Administrative HQs | National, Divisional, District headquarters | Distance-to-center calculations, central gravity |
| **`bgd_adminlines`** | Boundary LineStrings | Delimiting vector lines | Visualization of frontiers and borders |
| **`bgd_adminpoints`** | Unit Centroids / Labels | Point coordinates for each unit | Fast spatial indexing, distance matrices, labeling |

### Supported Spatial Formats in `src-1`:

```text
src-1/
├── bgd_admin_boundaries.geojson/   <-- Open GeoJSON RFC 7946 text format (Single files per layer)
├── bgd_admin_boundaries.shp/       <-- ESRI Shapefile multi-file format (.shp, .shx, .dbf, .prj, .cpg)
├── bgd_admin_boundaries.gdb/       <-- ESRI File Geodatabase (binary storage directory)
└── bgd_admin_boundaries(bgd_admin0).csv <-- Flat tabular file with lat/lon centroids
```

1. **GeoJSON (`.geojson`)**:
   - Human-readable JSON formatted according to RFC 7946.
   - Structured as a `FeatureCollection` with an array of `Feature` items containing `geometry` (coordinates in longitude, latitude order) and `properties` (attribute dictionary).
   - Coordinate reference system defaults to **WGS 84 (EPSG:4326)**.

2. **ESRI Shapefile (`.shp`)**:
   - A multi-file collection where all files must share the same base name:
     - `.shp`: The core vector geometry.
     - `.shx`: Positional index of geometry records.
     - `.dbf`: Columnar attributes stored in dBase IV format.
     - `.prj`: Coordinate Reference System metadata (Well-Known Text / WKT).
     - `.cpg`: Code page character encoding (e.g., UTF-8).

3. **File Geodatabase (`.gdb`)**:
   - Proprietary ESRI directory structure containing multiple relational vector layers compressed into optimized binary tables. Read using GDAL/OGR drivers (`openfilegdb`).

4. **Delimited Text (`.csv`)**:
   - Tabular format with centroid latitude and longitude columns (`center_lat`, `center_lon`). Can be converted into spatial points on the fly.

---

## 3. How to View Geospatial Datasets in the IDE

### Option 1: VS Code / Antigravity IDE Extensions (Zero-Code Visual Inspection)

You can preview geospatial files directly inside the editor without running Python:

1. **Geo Data Viewer** (by *RandomFractals Inc.*):
   - Supports `.geojson`, `.shp`, `.gdb`, and `.csv`.
   - Renders a multi-layer interactive Leaflet map inside an IDE tab with pan, zoom, layer toggle, and attribute inspection.
   - *How to install*: Open the Extensions panel (`Ctrl+Shift+X`), search for `Geo Data Viewer`, and click **Install**.
2. **VS Code Map Preview** (by *Jan Källman*):
   - Right-click any `.geojson` file in the Explorer pane and choose **"Map Preview"**.
3. **Data Wrangler / Rainbow CSV / Excel Viewer**:
   - For opening `.csv` files and `.dbf` attribute tables with syntax highlighting and instant column profiling.

---

### Option 2: Interactive In-IDE Exploration with Python & Jupyter Notebooks

With Python, the standard library is [`geopandas`](https://geopandas.org/). Calling `.explore()` generates an interactive Leaflet web map embedded directly in VS Code / Antigravity IDE notebooks:

```python
import geopandas as gpd

# Load Bangladesh District boundaries (Admin 2)
gdf_districts = gpd.read_file("Project.ML/dataset/src-1/bgd_admin_boundaries.geojson/bgd_admin2.geojson")

# Inspect tabular metadata
print(gdf_districts.head())
print(gdf_districts.crs)

# Interactive map rendered right inside Jupyter Notebook / IDE
gdf_districts.explore(
    column="adm1_name",     # Color by Division
    tooltip=["adm2_name", "adm1_name"],
    popup=True,
    legend=True
)
```

---

### Option 3: Generating Standalone Interactive HTML Maps (Folium)

If working in pure `.py` scripts without a notebook, you can export an interactive HTML map and preview it using the **Live Server** extension (`ms-vscode.live-server`) already installed in your IDE:

```python
import folium
import geopandas as gpd

# Load Admin 1 (Divisions)
gdf_divisions = gpd.read_file("Project.ML/dataset/src-1/bgd_admin_boundaries.geojson/bgd_admin1.geojson")

# Create a Folium base map centered on Bangladesh
m = folium.Map(location=[23.6850, 90.3563], zoom_start=7, tiles="CartoDB positron")

# Add boundaries as a GeoJson layer with tooltips
folium.GeoJson(
    gdf_divisions,
    name="Divisions",
    tooltip=folium.GeoJsonTooltip(fields=["adm1_name"], aliases=["Division:"]),
    style_function=lambda x: {
        "fillColor": "#3388ff",
        "color": "#002244",
        "weight": 1.5,
        "fillOpacity": 0.4
    }
).add_to(m)

# Save to HTML
m.save("bangladesh_divisions_map.html")
print("Saved map! Right-click 'bangladesh_divisions_map.html' and select 'Open with Live Server'.")
```

---

## 4. Key Spatial Operations in Machine Learning

Geospatial boundaries serve foundational functions in machine learning workflows:

### A. Point-in-Polygon (Spatial Joins)
When working with raw tabular datasets (e.g., patient records, incident reports, sensor locations) with GPS coordinates $(X_{\text{lon}}, Y_{\text{lat}})$, spatial joins map each point to its corresponding administrative polygon:

$$\text{Point}(x, y) \in \mathcal{P}_i \implies \text{Assign Unit ID}_i$$

```python
import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

# Example: Patient triage coordinates
df_patients = pd.DataFrame({
    'patient_id': [101, 102],
    'lat': [23.8103, 22.3569],
    'lon': [90.4125, 91.7832]
})

# Convert to GeoDataFrame
geometry = [Point(xy) for xy in zip(df_patients['lon'], df_patients['lat'])]
gdf_patients = gpd.GeoDataFrame(df_patients, geometry=geometry, crs="EPSG:4326")

# Load district polygons
gdf_districts = gpd.read_file("Project.ML/dataset/src-1/bgd_admin_boundaries.geojson/bgd_admin2.geojson")

# Perform spatial join (sjoin)
joined = gpd.sjoin(gdf_patients, gdf_districts[['adm2_name', 'adm1_name', 'geometry']], how="left", predicate="within")
```

### B. Spatial Feature Engineering
1. **Distance to Nearest Facility / Capital**:
   Euclidean distance in projected coordinate space ($d = \sqrt{\Delta x^2 + \Delta y^2}$) or Haversine great-circle distance.
2. **Regional Aggregations & Target Encoding**:
   Aggregating demographic, disease prevalence, or triage priority rates at district or upazila levels.
3. **Spatial Autocorrelation**:
   Capturing spatial lag features (e.g., Moran's $I$) where neighboring districts influence local predictions.

---

## 5. Pitfalls & Best Practices

1. **Coordinate Order ($[X, Y]$ vs. $[\text{Lat}, \text{Lon}]$)**:
   - In GeoJSON / GIS standards: coordinates are ordered $[X, Y]$ which corresponds to $[\text{Longitude}, \text{Latitude}]$.
   - In standard human speech or Google Maps: coordinates are quoted as $(\text{Latitude}, \text{Longitude})$.
   - *Trap*: Swapping coordinates will place Bangladesh in the middle of Antarctica or the Indian Ocean.
2. **CRS (Coordinate Reference System) Mismatches**:
   - Geometric operations like area and distance calculations require projected coordinates (e.g., UTM Zone 45N / 46N, or BTM - Bangladesh Transverse Mercator: `EPSG:3106`).
   - Computing `.area` or `.distance` on geographic coordinates (`EPSG:4326`) yields values in square degrees, not square meters.
   - *Remedy*: Use `gdf.to_crs(epsg=3106)` before calculating areas or buffers.
3. **File Size & Rendering Performance**:
   - `bgd_admin3.geojson` is over 50 MB with detailed polygon coordinates.
   - For fast visualization, simplify geometries using `gdf['geometry'] = gdf['geometry'].simplify(tolerance=0.001)`.

---

## 7. Project Viability Analysis: URP + SAM (RAJUK Urban Sprawl & FAR Arbitrage)

### A. Context & Proposal Alignment
In the domain selection blueprint (`Project.ML/prompts/Gemini_ML-Project-Domain-Selection_20261104-2237.md`), **Project 1 (URP + SAM)** seeks to develop an automated GeoAI and spatial machine learning framework combining:
1. **SAM AI (`samgeo`)** satellite computer vision for building footprint and land-cover segmentation.
2. **Spatial Analysis in Macroecology (SAM)** spatial econometrics (Moran's $I$, LISA, Spatial Eigenvector Mapping / SEVM).
3. **Structured-Data Tree Ensembles (`DT+RF+XGB+LGB`)** to predict informal sprawl and optimize Floor Area Ratio (FAR) block-unification arbitrage across Greater Dhaka ($1,528\text{ sq. km}$ RAJUK jurisdiction).

### B. Role of `Project.ML/dataset/src-1`
The dataset in `src-1` contains the official Humanitarian Data Exchange (HDX) / BBS Bangladesh administrative boundary files. Under Section 2 ("List of Sources") of the project proposal, **this dataset is explicitly listed as a mandatory core input**:

$$\text{Data Sources} \supset \text{"Humanitarian Data Exchange (HDX) / BBS subnational administrative boundary shapefiles"}$$

#### 1. What `src-1` Specifically Contributes:
- **Spatial Bounding & Area-of-Interest (AOI) Masking**:
  By querying `bgd_admin3.geojson` for divisions and districts around the capital (`adm2_name` $\in$ `['Dhaka', 'Gazipur', 'Narayanganj']`), student researchers isolate the 19 core and fringe upazilas/thanas (e.g., *Savar, Keraniganj, Rupganj, Kaliganj, Dhamrai, Gazipur Sadar*) that define RAJUK's expansion corridors.
- **Hierarchical Spatial Joins**:
  Enables aggregating fine-grained raster building footprints or scraped real estate listings into formal statutory units.
- **Spatial Autocorrelation Baselines**:
  Provides polygon geometries to compute geographic adjacency weight matrices ($W$), boundary shared-lengths, and Moran's $I$ spatial lag features.
- **Centroid Coordinates**:
  `bgd_admincapitals` and `bgd_adminpoints` provide spatial anchors for computing distance metrics to key urban centers.

#### 2. What Must Be Sourced Externally to Complete Project 1:
While `src-1` provides the spatial container, the project requires three complementary data streams:
1. **Satellite Rasters (Google Earth Engine / Sentinel-2 / Landsat)**: Multi-temporal optical tiles to feed Meta's Segment Anything Model (`samgeo`) for building footprints and water indices (NDVI/MNDWI).
2. **Regulatory & DAP Zoning Maps**: RAJUK DAP (2022–2035) planning block and flood-flow conservation shapefiles (sub-upazila zoning layers).
3. **Cadastral & PropTech Attributes**: OpenStreetMap road widths (driving Plot FAR), MRT station points (driving TOD bonus FAR), and scraped listing prices (Bproperty/Bikroy).

---

## 8. References & Documentation

- **Humanitarian Data Exchange (HDX)**: [Bangladesh Administrative Boundaries (COD-AB)](https://data.humdata.org/)
- **RFC 7946 Standard**: [The GeoJSON Format Specification](https://datatracker.ietf.org/doc/html/rfc7946)
- **GeoPandas Documentation**: [https://geopandas.org/en/stable/](https://geopandas.org/en/stable/)
- **Shapely Geometric Objects**: [https://shapely.readthedocs.io/](https://shapely.readthedocs.io/)
- **Folium Interactive Maps**: [https://python-visualization.github.io/folium/](https://python-visualization.github.io/folium/)
- **Géron, Aurélien (2022)**. *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd ed.). O'Reilly Media (Spatial Data Handling).

