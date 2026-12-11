"""
DATA 311 — Commuter Survey Interactive Map (Simplified)
=======================================================

The hover tooltip intentionally contains ONLY:
  1. geocode_location
  2. Valhalla Network Routes (walking, bicycling, driving)
  3. Nearest HTA Transit Stop (name, straight-line distance, routes)

Removed:
  * OTP / scheduled transit calculations and status
  * distance-to-library / straight-line origin-to-library display
  * origin coordinates, location_id, geocode_location_type, ObjectId
  * dashed origin-to-library connector lines
  * transit itinerary / transit-leg export

Preserved map elements:
  * Folium interactive map
  * Esri Street Map and Esri Imagery layers
  * MarkerCluster and blue bus survey markers
  * Library destination marker and original 0.5-mile buffer

Install:
    pip install pandas requests folium tqdm

Run:
    python commuter_routing_map_simplified.py
"""

from __future__ import annotations

import html
import json
import math
import time
import zipfile
from pathlib import Path
from typing import Any

import folium
import pandas as pd
import requests
from folium.plugins import MarkerCluster
from tqdm import tqdm


# =============================================================================
# 1. FILE PATHS
# =============================================================================

INPUT_FILE = Path(
    r"C:\Users\MARE\Documents\data311_project2\data\Latitude and Longitude Transit.csv"
)

OUTPUT_DIR = Path(
    r"C:\Users\MARE\OneDrive\Documents\data311_project2\data\processed"
)

OUTPUT_MAP = OUTPUT_DIR / "commuter_survey_interactive_routing_map.html"
OUTPUT_ENRICHED_CSV = OUTPUT_DIR / "commuter_survey_routing_enriched.csv"

CACHE_DIR = OUTPUT_DIR / "routing_cache"
VALHALLA_CACHE_FILE = CACHE_DIR / "valhalla_routes.json"


# =============================================================================
# 2. INPUT COLUMNS
# =============================================================================

LAT_COL = "latitude"
LON_COL = "longitude"
GEOCODE_COL = "geocode_location"


# =============================================================================
# 3. DESTINATION AND MAP CONFIGURATION
# =============================================================================

# Retained from the original Folium map. Verify against the library entrance.
LIBRARY_LAT = 40.8196
LIBRARY_LON = -124.0617
DESTINATION_NAME = "Cal Poly Humboldt — Library"

BUFFER_METERS = 804.67  # 0.5 miles
MAP_CENTER = [40.8665, -124.0828]
MAP_ZOOM_START = 11


# =============================================================================
# 4. ROUTING / GTFS CONFIGURATION
# =============================================================================

VALHALLA_URL = "https://valhalla1.openstreetmap.de"

HTA_GTFS_URL = "https://hta.optibus.co/public_api/v1/feeds/gtfs"
HTA_GTFS_FALLBACK_URL = (
    "https://data.trilliumtransit.com/gtfs/humboldtcounty-ca-us/"
    "humboldtcounty-ca-us.zip"
)

REQUEST_TIMEOUT_SECONDS = 60
VALHALLA_REQUEST_DELAY_SECONDS = 1.1
COORDINATE_ROUNDING = 6


# =============================================================================
# 5. SESSION AND GENERAL HELPERS
# =============================================================================

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "DATA311-CalPolyHumboldt-CommuterMap/2.0",
})


def section(title: str) -> None:
    print("\n" + "=" * 84)
    print(title)
    print("=" * 84)


def safe_float(value: Any) -> float | None:
    try:
        result = float(value)
        if math.isnan(result) or math.isinf(result):
            return None
        return result
    except (TypeError, ValueError):
        return None


def format_number(value: Any, digits: int = 2, suffix: str = "") -> str:
    number = safe_float(value)
    return "Unavailable" if number is None else f"{number:,.{digits}f}{suffix}"


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Straight-line distance in miles; used only for origin-to-stop distance."""
    radius_miles = 3958.8
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(d_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    )
    return 2 * radius_miles * math.asin(math.sqrt(a))


def coordinate_key(lat: float, lon: float) -> str:
    return f"{lat:.{COORDINATE_ROUNDING}f},{lon:.{COORDINATE_ROUNDING}f}"


def read_cache(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        print(f"WARNING: Could not read cache; starting fresh: {path}")
        return {}


def write_cache(path: Path, cache: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(".tmp")
    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(cache, file, indent=2)
    temp_path.replace(path)


def safe_text(value: Any) -> str:
    if value is None or pd.isna(value) or str(value).strip() == "":
        return "Unavailable"
    return html.escape(str(value))


# =============================================================================
# 6. LOAD AND VALIDATE SURVEY DATA
# =============================================================================

def load_survey_data() -> pd.DataFrame:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Survey CSV not found:\n{INPUT_FILE}\n\n"
            "Update INPUT_FILE in Section 1 to the correct location."
        )

    data = pd.read_csv(INPUT_FILE)

    required = [LAT_COL, LON_COL, GEOCODE_COL]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise KeyError(
            f"Required columns are missing: {missing}\n"
            f"Columns found: {data.columns.tolist()}"
        )

    data[LAT_COL] = pd.to_numeric(data[LAT_COL], errors="coerce")
    data[LON_COL] = pd.to_numeric(data[LON_COL], errors="coerce")

    data["coordinate_valid"] = (
        data[LAT_COL].between(-90, 90)
        & data[LON_COL].between(-180, 180)
    )

    print(f"Survey records: {len(data):,}")
    print(f"Valid coordinate records: {int(data['coordinate_valid'].sum()):,}")
    return data


# =============================================================================
# 7. DOWNLOAD AND READ HTA GTFS
# =============================================================================

def download_gtfs() -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    gtfs_dir = CACHE_DIR / "hta_gtfs"
    zip_path = CACHE_DIR / "hta_gtfs.zip"

    if (gtfs_dir / "stops.txt").exists():
        print(f"Using cached GTFS extract: {gtfs_dir}")
        return gtfs_dir

    last_error = None
    for url in (HTA_GTFS_URL, HTA_GTFS_FALLBACK_URL):
        try:
            print(f"Downloading HTA GTFS: {url}")
            response = SESSION.get(url, timeout=120)
            response.raise_for_status()

            if not response.content.startswith(b"PK"):
                raise ValueError("GTFS response is not a ZIP archive.")

            zip_path.write_bytes(response.content)
            gtfs_dir.mkdir(parents=True, exist_ok=True)

            with zipfile.ZipFile(zip_path) as archive:
                archive.extractall(gtfs_dir)

            if not (gtfs_dir / "stops.txt").exists():
                raise FileNotFoundError("GTFS archive does not contain stops.txt.")

            return gtfs_dir
        except Exception as error:
            last_error = error
            print(f"GTFS source failed: {error}")

    raise RuntimeError(
        "Unable to download the HTA GTFS feed. Download the GTFS ZIP manually "
        f"and save it as {zip_path}."
    ) from last_error


def read_gtfs_table(folder: Path, filename: str) -> pd.DataFrame:
    path = folder / filename
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, dtype=str, low_memory=False)


def load_gtfs_stops() -> pd.DataFrame:
    folder = download_gtfs()
    stops = read_gtfs_table(folder, "stops.txt")
    trips = read_gtfs_table(folder, "trips.txt")
    routes = read_gtfs_table(folder, "routes.txt")
    stop_times = read_gtfs_table(folder, "stop_times.txt")

    required = {"stop_id", "stop_name", "stop_lat", "stop_lon"}
    if not required.issubset(stops.columns):
        raise ValueError(
            f"GTFS stops.txt is missing columns: {required - set(stops.columns)}"
        )

    stops["stop_lat"] = pd.to_numeric(stops["stop_lat"], errors="coerce")
    stops["stop_lon"] = pd.to_numeric(stops["stop_lon"], errors="coerce")
    stops = stops.dropna(subset=["stop_lat", "stop_lon"]).copy()
    stops["routes_serving_stop"] = ""

    if (
        not trips.empty
        and not routes.empty
        and not stop_times.empty
        and {"trip_id", "route_id"}.issubset(trips.columns)
        and "route_id" in routes.columns
        and {"trip_id", "stop_id"}.issubset(stop_times.columns)
    ):
        route_columns = [
            column for column in
            ("route_id", "route_short_name", "route_long_name")
            if column in routes.columns
        ]
        trip_routes = trips[["trip_id", "route_id"]].merge(
            routes[route_columns].drop_duplicates("route_id"),
            on="route_id",
            how="left",
        )

        short = (
            trip_routes["route_short_name"].fillna("").str.strip()
            if "route_short_name" in trip_routes.columns
            else trip_routes["route_id"].fillna("")
        )
        long = (
            trip_routes["route_long_name"].fillna("").str.strip()
            if "route_long_name" in trip_routes.columns
            else pd.Series("", index=trip_routes.index)
        )
        trip_routes["route_label"] = (
            short.where(short.ne(""), trip_routes["route_id"].fillna(""))
            + " " + long
        ).str.strip()

        stop_route_map = (
            stop_times[["trip_id", "stop_id"]]
            .drop_duplicates()
            .merge(
                trip_routes[["trip_id", "route_label"]].drop_duplicates(),
                on="trip_id",
                how="left",
            )
            .dropna(subset=["route_label"])
            .groupby("stop_id")["route_label"]
            .apply(lambda values: "; ".join(sorted(set(values))))
            .to_dict()
        )
        stops["routes_serving_stop"] = (
            stops["stop_id"].map(stop_route_map).fillna("")
        )

    print(f"HTA stops loaded: {len(stops):,}")
    return stops


# =============================================================================
# 8. NEAREST HTA TRANSIT STOP
# =============================================================================

def nearest_transit_stop(
    origin_lat: float,
    origin_lon: float,
    stops: pd.DataFrame,
) -> dict:
    distances = stops.apply(
        lambda stop: haversine_miles(
            origin_lat,
            origin_lon,
            float(stop["stop_lat"]),
            float(stop["stop_lon"]),
        ),
        axis=1,
    )

    if distances.empty:
        return {
            "nearest_stop_name": None,
            "nearest_stop_straight_line_miles": None,
            "nearest_stop_routes": None,
        }

    nearest_index = distances.idxmin()
    nearest = stops.loc[nearest_index]

    return {
        "nearest_stop_name": str(nearest["stop_name"]),
        "nearest_stop_straight_line_miles": float(distances.loc[nearest_index]),
        "nearest_stop_routes": str(nearest.get("routes_serving_stop", "")),
    }


# =============================================================================
# 9. VALHALLA NETWORK ROUTING
# =============================================================================

def request_valhalla_route(
    origin_lat: float,
    origin_lon: float,
    costing: str,
) -> dict:
    endpoint = f"{VALHALLA_URL.rstrip('/')}/route"
    payload = {
        "locations": [
            {"lat": origin_lat, "lon": origin_lon},
            {"lat": LIBRARY_LAT, "lon": LIBRARY_LON},
        ],
        "costing": costing,
        "directions_options": {"units": "miles"},
    }

    response = SESSION.post(
        endpoint,
        json=payload,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()

    summary = response.json()["trip"]["summary"]
    seconds = safe_float(summary.get("time"))

    return {
        "status": "ok",
        "route_miles": safe_float(summary.get("length")),
        "route_minutes": round(seconds / 60, 1) if seconds is not None else None,
        "error": None,
    }


def get_valhalla_route(
    latitude: float,
    longitude: float,
    costing: str,
    cache: dict,
) -> dict:
    key = (
        f"{coordinate_key(latitude, longitude)}|{costing}|"
        f"{LIBRARY_LAT}|{LIBRARY_LON}"
    )
    if key in cache:
        return cache[key]

    try:
        result = request_valhalla_route(latitude, longitude, costing)
    except Exception as error:
        result = {
            "status": "error",
            "route_miles": None,
            "route_minutes": None,
            "error": str(error)[:300],
        }

    cache[key] = result
    write_cache(VALHALLA_CACHE_FILE, cache)
    time.sleep(VALHALLA_REQUEST_DELAY_SECONDS)
    return result


# =============================================================================
# 10. CALCULATE METRICS FOR UNIQUE ORIGINS
# =============================================================================

def calculate_metrics(
    survey: pd.DataFrame,
    stops: pd.DataFrame,
) -> pd.DataFrame:
    cache = read_cache(VALHALLA_CACHE_FILE)
    valid = survey.loc[survey["coordinate_valid"]]

    unique_origins = (
        valid[[LAT_COL, LON_COL]]
        .drop_duplicates()
        .sort_values([LAT_COL, LON_COL])
        .reset_index(drop=True)
    )

    print(f"Unique coordinate pairs: {len(unique_origins):,}")
    print(f"Existing Valhalla cache entries: {len(cache):,}")

    lookup = {}

    for latitude, longitude in tqdm(
        unique_origins[[LAT_COL, LON_COL]].itertuples(index=False, name=None),
        total=len(unique_origins),
        desc="Calculating Valhalla and nearest-stop metrics",
    ):
        latitude, longitude = float(latitude), float(longitude)
        key = coordinate_key(latitude, longitude)

        result = {}

        for costing, prefix in (
            ("pedestrian", "walk"),
            ("bicycle", "bike"),
            ("auto", "drive"),
        ):
            route = get_valhalla_route(latitude, longitude, costing, cache)
            result[f"{prefix}_route_status"] = route.get("status")
            result[f"{prefix}_route_miles"] = route.get("route_miles")
            result[f"{prefix}_time_minutes"] = route.get("route_minutes")
            result[f"{prefix}_route_error"] = route.get("error")

        result.update(nearest_transit_stop(latitude, longitude, stops))
        lookup[key] = result

    metric_rows = []
    for key, values in lookup.items():
        metric_rows.append({"coordinate_key": key, **values})
    metrics = pd.DataFrame(metric_rows)

    enriched = survey.copy()
    enriched["coordinate_key"] = None
    mask = enriched["coordinate_valid"]
    enriched.loc[mask, "coordinate_key"] = enriched.loc[mask].apply(
        lambda row: coordinate_key(row[LAT_COL], row[LON_COL]),
        axis=1,
    )

    return enriched.merge(
        metrics,
        on="coordinate_key",
        how="left",
        validate="many_to_one",
    )


# =============================================================================
# 11. HOVER TOOLTIP — ONLY THE THREE REQUESTED SECTIONS
# =============================================================================

def build_hover_tooltip(row: pd.Series) -> str:
    geocode_location = safe_text(row.get(GEOCODE_COL))

    def number(field: str, digits: int, suffix: str) -> str:
        return format_number(row.get(field), digits, suffix)

    return f"""
    <div style="
        width: 320px;
        max-width: 320px;
        font-family: Arial, sans-serif;
        font-size: 12px;
        line-height: 1.5;
        white-space: normal;
    ">
      <div style="
          font-size: 14px;
          font-weight: bold;
          border-bottom: 1px solid #777;
          padding-bottom: 5px;
          margin-bottom: 7px;
      ">Geocode Location</div>

      <div>{geocode_location}</div>

      <div style="margin-top:9px;font-weight:bold;">
        Valhalla Network Routes
      </div>
      <div>Walking: {number('walk_route_miles', 2, ' mi')} ·
        {number('walk_time_minutes', 1, ' min')}</div>
      <div>Bicycling: {number('bike_route_miles', 2, ' mi')} ·
        {number('bike_time_minutes', 1, ' min')}</div>
      <div>Driving: {number('drive_route_miles', 2, ' mi')} ·
        {number('drive_time_minutes', 1, ' min')}</div>

      <div style="margin-top:9px;font-weight:bold;">
        Nearest HTA Transit Stop
      </div>
      <div>{safe_text(row.get('nearest_stop_name'))}</div>
      <div>Stop distance (straight-line):
        {number('nearest_stop_straight_line_miles', 2, ' mi')}</div>
      <div>Routes serving stop:
        {safe_text(row.get('nearest_stop_routes'))}</div>
    </div>
    """


# =============================================================================
# 12. BUILD FOLIUM MAP
# =============================================================================

def build_interactive_map(enriched: pd.DataFrame) -> None:
    map_object = folium.Map(
        location=MAP_CENTER,
        zoom_start=MAP_ZOOM_START,
        tiles=None,
        control_scale=True,
    )

    folium.TileLayer(
        tiles=(
            "https://server.arcgisonline.com/ArcGIS/rest/services/"
            "World_Street_Map/MapServer/tile/{z}/{y}/{x}"
        ),
        attr="Tiles &copy; Esri",
        name="Esri Street Map",
        overlay=False,
        control=True,
    ).add_to(map_object)

    folium.TileLayer(
        tiles=(
            "https://server.arcgisonline.com/ArcGIS/rest/services/"
            "World_Imagery/MapServer/tile/{z}/{y}/{x}"
        ),
        attr="Tiles &copy; Esri",
        name="Esri Imagery",
        overlay=False,
        control=True,
    ).add_to(map_object)

    # Keep the library destination marker and original 0.5-mile buffer.
    folium.Marker(
        location=[LIBRARY_LAT, LIBRARY_LON],
        tooltip=DESTINATION_NAME,
        popup=folium.Popup(
            f"<b>{html.escape(DESTINATION_NAME)}</b><br>"
            f"Latitude: {LIBRARY_LAT}<br>Longitude: {LIBRARY_LON}",
            max_width=300,
        ),
        icon=folium.Icon(color="red", icon="book", prefix="fa"),
    ).add_to(map_object)

    folium.Circle(
        location=[LIBRARY_LAT, LIBRARY_LON],
        radius=BUFFER_METERS,
        color="red",
        weight=2,
        fill=True,
        fill_color="red",
        fill_opacity=0.10,
        tooltip="0.5-mile buffer around the library",
    ).add_to(map_object)

    marker_cluster = MarkerCluster(
        name="Commuter Survey Origins",
        disableClusteringAtZoom=12,
    ).add_to(map_object)

    valid_rows = enriched.loc[enriched["coordinate_valid"]]

    for _, row in tqdm(
        valid_rows.iterrows(),
        total=len(valid_rows),
        desc="Adding survey bus markers",
    ):
        folium.Marker(
            location=[float(row[LAT_COL]), float(row[LON_COL])],
            icon=folium.Icon(color="blue", icon="bus", prefix="fa"),
            tooltip=folium.Tooltip(
                build_hover_tooltip(row),
                sticky=True,
                parse_html=True,
                style=(
                    "background-color:white;"
                    "border:1px solid #555;"
                    "border-radius:4px;"
                    "padding:8px;"
                ),
            ),
        ).add_to(marker_cluster)

    folium.LayerControl(collapsed=False).add_to(map_object)

    if not valid_rows.empty:
        bounds = [
            [float(valid_rows[LAT_COL].min()), float(valid_rows[LON_COL].min())],
            [float(valid_rows[LAT_COL].max()), float(valid_rows[LON_COL].max())],
            [LIBRARY_LAT, LIBRARY_LON],
        ]
        map_object.fit_bounds(bounds, padding=(25, 25))

    OUTPUT_MAP.parent.mkdir(parents=True, exist_ok=True)
    map_object.save(str(OUTPUT_MAP))


# =============================================================================
# 13. MAIN WORKFLOW
# =============================================================================

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    section("1. LOAD COMMUTER SURVEY DATA")
    survey = load_survey_data()

    section("2. LOAD HTA GTFS STOPS AND ROUTE INFORMATION")
    stops = load_gtfs_stops()

    section("3. CALCULATE VALHALLA ROUTES AND NEAREST HTA STOPS")
    enriched = calculate_metrics(survey, stops)

    section("4. EXPORT ENRICHED CSV")
    enriched.to_csv(OUTPUT_ENRICHED_CSV, index=False)
    print(f"Enriched CSV saved:\n{OUTPUT_ENRICHED_CSV}")

    section("5. BUILD INTERACTIVE FOLIUM MAP")
    build_interactive_map(enriched)
    print(f"Interactive HTML map saved:\n{OUTPUT_MAP}")

    section("6. ROUTING STATUS SUMMARY")
    for column in ("walk_route_status", "bike_route_status", "drive_route_status"):
        if column in enriched.columns:
            print(f"\n{column}:")
            print(enriched[column].value_counts(dropna=False).to_string())

    print("\nCompleted.")
    print("Hover over a blue bus marker to view the three retained information sections.")


if __name__ == "__main__":
    main()
