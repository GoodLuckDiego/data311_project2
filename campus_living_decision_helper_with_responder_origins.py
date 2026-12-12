from __future__ import annotations

import html
import json
import math
import time
import zipfile
from pathlib import Path
from typing import Any
from math import radians, sin, cos, sqrt, atan2

import folium
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polyline
import pydeck as pdk
import requests
import streamlit as st
from folium.plugins import MarkerCluster
from streamlit_folium import st_folium
from geopy.geocoders import ArcGIS
from geopy.extra.rate_limiter import RateLimiter


  
# 1. STREAMLIT PAGE AND GLOBAL CONFIGURATION
  

st.set_page_config(
    page_title="Campus Living Decision Helper",
    page_icon="🚌",
    layout="wide",
)

st.title("Campus Living Decision Helper")

VALHALLA_URL = "https://valhalla1.openstreetmap.de"
REQUEST_TIMEOUT_SECONDS = 60

LIBRARY_LAT = 40.8754
LIBRARY_LON = -124.0785
DESTINATION_NAME = "Cal Poly Humboldt — Library"
LIBRARY_BUFFER_METERS = 804.67

PROJECT_DIR = Path(__file__).resolve().parent

COMMUTER_SURVEY_CSV = (
    PROJECT_DIR / "data_copy" / "Latitude and Longitude Transit.csv"
)

OUTPUT_DIR = (
    Path.home()
    / "OneDrive"
    / "Documents"
    / "data311_project2"
    / "data"
    / "processed"
)

GTFS_LOCAL_PATH = PROJECT_DIR / "data_copy" / "raw" / "hta_gtfs"
GTFS_LOCAL_ZIP = PROJECT_DIR / "data_copy" / "raw" / "hta_gtfs.zip"

HTA_GTFS_URLS = [
    "https://hta.optibus.co/public_api/v1/feeds/gtfs",
    (
        "https://data.trilliumtransit.com/gtfs/humboldtcounty-ca-us/"
        "humboldtcounty-ca-us.zip"
    ),
]

# Optional second dataset: aggregated locations of survey responders.
# ZIP-level geocoding is intentional to avoid displaying individual home addresses.
POPULATION_RESPONDERS_CSV = Path(
    "data/processed/population_addresses_cleaned_processed.csv"
)
POPULATION_LOCATION_LEVEL = "zip"  # Supported: "zip" or "address".
POPULATION_GEOCODE_CACHE = OUTPUT_DIR / "current_location_cache.csv"
POPULATION_SUMMARY_CSV = OUTPUT_DIR / "population_location_summary.csv"

VALHALLA_DELAY_SECONDS = 1.1
COORDINATE_ROUNDING = 6

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "DATA311-CalPolyHumboldt-CampusLivingHelper/2.0",
    "X-Client-Id": "data311-calpolyhumboldt-classroom",
})


  
# 2. SHARED UTILITIES
  

def safe_float(value: Any) -> float | None:
    try:
        number = float(value)
        if not math.isfinite(number):
            return None
        return number
    except (TypeError, ValueError):
        return None


def format_metric(
    value: Any,
    digits: int = 2,
    suffix: str = ""
) -> str:
    number = safe_float(value)
    return (
        "Unavailable"
        if number is None
        else f"{number:,.{digits}f}{suffix}"
    )


def straight_line_miles(origin: dict, destination: dict) -> float:
    """Approximate great-circle distance in miles."""

    lat1 = radians(float(origin["lat"]))
    lat2 = radians(float(destination["lat"]))

    delta_lat = lat2 - lat1
    delta_lon = radians(
        float(destination["lon"]) - float(origin["lon"])
    )

    a = (
        sin(delta_lat / 2) ** 2
        + cos(lat1) * cos(lat2) * sin(delta_lon / 2) ** 2
    )

    return 3958.8 * 2 * atan2(
        sqrt(max(0, a)),
        sqrt(max(0, 1 - a)),
    )


def coordinate_key(lat: float, lon: float) -> str:
    return f"{lat:.{COORDINATE_ROUNDING}f},{lon:.{COORDINATE_ROUNDING}f}"


def html_value(value: Any) -> str:
    if value is None or pd.isna(value) or str(value).strip() == "":
        return "Unavailable"

    return html.escape(str(value))


  
# 3. ORIGINAL CAMPUS LIVING HELPER — VALHALLA ROUTING
  

def valhalla_route(
    origin: dict,
    destination: dict,
    costing: str = "pedestrian"
) -> dict:

    """Request a route between two latitude/longitude locations."""

    payload = {
        "locations": [
            {"lat": origin["lat"], "lon": origin["lon"]},
            {"lat": destination["lat"], "lon": destination["lon"]},
        ],
        "costing": costing,
        "directions_options": {"units": "miles"},
    }

    response = SESSION.post(
        f"{VALHALLA_URL.rstrip('/')}/route",
        json=payload,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )

    response.raise_for_status()

    return response.json()


def summarize_route(result: dict) -> dict:

    """Return route distance and estimated travel time."""

    summary = result["trip"]["summary"]

    return {
        "distance_miles": float(summary["length"]),
        "time_minutes": float(summary["time"]) / 60,
    }


def geocode_address(address: str) -> tuple[dict, str]:

    """Convert a U.S. street address into coordinates using the Census API."""

    response = SESSION.get(
        "https://geocoding.geo.census.gov/geocoder/locations/onelineaddress",
        params={
            "address": address,
            "benchmark": "Public_AR_Current",
            "format": "json",
        },
        timeout=30,
    )

    response.raise_for_status()

    matches = response.json()["result"]["addressMatches"]

    if not matches:
        raise ValueError(
            f"Could not find: {address}. Include the street number, street "
            "name, city, and state."
        )

    if len(matches) > 1:
        raise ValueError(
            f"More than one match found for: {address}. Add a ZIP code or "
            "a more specific address."
        )

    match = matches[0]

    return {
        "lat": float(match["coordinates"]["y"]),
        "lon": float(match["coordinates"]["x"]),
    }, match["matchedAddress"]


  
# 4. ORIGINAL SAVED-DESTINATION LOOKUP
  

def find_saved_places(
    lat: float,
    lon: float,
    radius_miles: float,
    category: str,
) -> list[dict]:

    """Find nearby destinations from the project's destinations.csv."""

    csv_path = PROJECT_DIR / "data" / "raw" / "destinations.csv"

    if not csv_path.is_file():
        raise ValueError(
            "Missing destinations.csv. Place it inside the project's "
            "data/raw folder."
        )

    destinations = pd.read_csv(csv_path)

    required = {"category", "lat", "lon", "name"}

    if not required.issubset(destinations.columns):
        raise ValueError(
            "destinations.csv must contain: "
            + ", ".join(sorted(required))
        )

    matching = destinations[
        destinations["category"].astype(str).str.lower() == category.lower()
    ].copy()

    origin = {"lat": lat, "lon": lon}

    places = []

    for place in matching.to_dict(orient="records"):

        place_lat = safe_float(place.get("lat"))
        place_lon = safe_float(place.get("lon"))

        if place_lat is None or place_lon is None:
            continue

        distance = straight_line_miles(
            origin,
            {"lat": place_lat, "lon": place_lon},
        )

        if distance <= radius_miles:

            place["lat"] = place_lat
            place["lon"] = place_lon
            place["straight_line_miles"] = distance

            places.append(place)

    return sorted(
        places,
        key=lambda place: place["straight_line_miles"]
    )


def find_supermarkets(
    lat: float,
    lon: float,
    radius_miles: float
) -> list[dict]:

    return find_saved_places(
        lat, lon, radius_miles, "supermarket"
    )[:10]


def find_department_stores(
    lat: float,
    lon: float,
    radius_miles: float
) -> list[dict]:

    return find_saved_places(
        lat, lon, radius_miles, "department_store"
    )


def find_gas_stations(
    lat: float,
    lon: float,
    radius_miles: float
) -> list[dict]:

    return find_saved_places(
        lat, lon, radius_miles, "gas_station"
    )


  
# 5. ORIGINAL PYDECK ROUTE MAP
  

def show_route_map(
    result: dict,
    origin: dict,
    destination: dict,
    destination_name: str,
) -> None:

    """Display Valhalla's route and its endpoints using Pydeck."""

    paths = []

    for leg in result["trip"].get("legs", []):

        coordinates = polyline.decode(
            leg["shape"],
            precision=6
        )

        path = [[lon, lat] for lat, lon in coordinates]

        if path:
            paths.append({
                "path": path,
                "label": "Calculated route"
            })

    if not paths:
        st.warning(
            "Travel time was calculated, but no route shape was returned."
        )
        return

    markers = [
        {
            "position": [origin["lon"], origin["lat"]],
            "label": "Starting address",
            "color": [0, 150, 80],
        },
        {
            "position": [destination["lon"], destination["lat"]],
            "label": destination_name,
            "color": [220, 50, 50],
        },
    ]

    route_layer = pdk.Layer(
        "PathLayer",
        data=paths,
        get_path="path",
        get_color=[30, 110, 230],
        get_width=4,
        width_min_pixels=4,
        width_max_pixels=4,
        pickable=True,
    )

    marker_layer = pdk.Layer(
        "ScatterplotLayer",
        data=markers,
        get_position="position",
        get_fill_color="color",
        get_radius=8,
        radius_min_pixels=6,
        radius_max_pixels=8,
        pickable=True,
    )

    points = [
        point
        for route in paths
        for point in route["path"]
    ]

    points.extend(
        marker["position"] for marker in markers
    )

    if len({tuple(point) for point in points}) == 1:

        view = pdk.ViewState(
            longitude=points[0][0],
            latitude=points[0][1],
            zoom=15,
        )

    else:

        view = pdk.data_utils.compute_view(points)
        view.zoom = min(view.zoom - 0.5, 16)

    st.pydeck_chart(
        pdk.Deck(
            layers=[route_layer, marker_layer],
            initial_view_state=view,
            map_provider="carto",
            map_style="light",
            tooltip={"text": "{label}"},
        ),
        height=450,
    )

    st.caption(
        "Blue: calculated route · Green: starting address · Red: destination. "
        "Address pins may be slightly away from the routed street or path."
    )


  
# 6. COMMUTER SURVEY — INPUT DATA AND GTFS
  

def find_column(
    dataframe: pd.DataFrame,
    candidates: list[str],
    required: bool = True,
) -> str | None:

    """Find a column without depending on capitalization or surrounding spaces."""

    normalized = {
        str(column).strip().lower(): column
        for column in dataframe.columns
    }

    for candidate in candidates:

        match = normalized.get(candidate.strip().lower())

        if match is not None:
            return match

    if required:
        raise ValueError(
            f"Could not find any of these columns: {candidates}. "
            f"Available columns: {list(dataframe.columns)}"
        )

    return None


def load_survey_dataframe() -> pd.DataFrame:

    """
    Load the commuter survey exclusively from the configured CSV path.

    No user-facing file upload is provided.
    """

    if not COMMUTER_SURVEY_CSV.is_file():

        raise FileNotFoundError(
            "The configured commuter survey data file could not be found. "
            "Please contact the application administrator."
        )

    dataframe = pd.read_csv(COMMUTER_SURVEY_CSV)

    lat_col = find_column(
        dataframe,
        ["latitude", "lat", "Latitude", "LATITUDE"]
    )

    lon_col = find_column(
        dataframe,
        ["longitude", "lon", "long", "Longitude", "LONGITUDE"]
    )

    geocode_col = find_column(
        dataframe,
        ["geocode_location", "geocode location", "Geocode Location"],
        required=False,
    )

    if geocode_col is None:

        dataframe["geocode_location"] = "Unavailable"
        geocode_col = "geocode_location"

    dataframe = dataframe.copy()

    dataframe["_latitude"] = pd.to_numeric(
        dataframe[lat_col],
        errors="coerce"
    )

    dataframe["_longitude"] = pd.to_numeric(
        dataframe[lon_col],
        errors="coerce"
    )

    dataframe["_geocode_location"] = (
        dataframe[geocode_col].fillna("Unavailable")
    )

    valid = (
        dataframe["_latitude"].between(-90, 90)
        & dataframe["_longitude"].between(-180, 180)
    )

    dataframe["_coordinate_valid"] = valid

    return dataframe


def _extract_gtfs_zip(
    zip_path: Path,
    destination: Path
) -> Path:

    destination.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(destination)

    if (destination / "stops.txt").exists():
        return destination

    stop_files = list(destination.rglob("stops.txt"))

    if stop_files:
        return stop_files[0].parent

    raise ValueError(
        "The selected ZIP does not contain a GTFS stops.txt file."
    )


@st.cache_data(ttl=3600, show_spinner=False)
def load_gtfs_stops_cached(
    local_directory: str,
    local_zip: str
) -> pd.DataFrame:

    """Load stop locations and route labels from a local or downloaded GTFS feed."""

    directory = Path(local_directory)
    zip_file = Path(local_zip)

    if (directory / "stops.txt").exists():

        gtfs_folder = directory

    elif zip_file.exists():

        gtfs_folder = _extract_gtfs_zip(
            zip_file,
            directory
        )

    else:

        directory.mkdir(parents=True, exist_ok=True)

        last_error = None
        downloaded = False

        for url in HTA_GTFS_URLS:

            try:

                response = SESSION.get(
                    url,
                    timeout=90
                )

                response.raise_for_status()

                if not response.content.startswith(b"PK"):
                    raise ValueError(
                        "The response was not a GTFS ZIP archive."
                    )

                zip_file.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )

                zip_file.write_bytes(response.content)

                gtfs_folder = _extract_gtfs_zip(
                    zip_file,
                    directory
                )

                downloaded = True
                break

            except Exception as error:

                last_error = error

        if not downloaded:

            raise RuntimeError(
                "Could not load HTA GTFS from the configured URLs. "
                "Download the current GTFS ZIP and place it at "
                f"{zip_file}, or extract it into {directory}. "
                f"Last error: {last_error}"
            )

    def read_table(name: str) -> pd.DataFrame:

        path = gtfs_folder / name

        return (
            pd.read_csv(path, dtype=str, low_memory=False)
            if path.exists()
            else pd.DataFrame()
        )

    stops = read_table("stops.txt")
    trips = read_table("trips.txt")
    routes = read_table("routes.txt")
    stop_times = read_table("stop_times.txt")

    required = {
        "stop_id",
        "stop_name",
        "stop_lat",
        "stop_lon"
    }

    if not required.issubset(stops.columns):

        raise ValueError(
            f"GTFS stops.txt is missing required fields: "
            f"{required - set(stops.columns)}"
        )

    stops["stop_lat"] = pd.to_numeric(
        stops["stop_lat"],
        errors="coerce"
    )

    stops["stop_lon"] = pd.to_numeric(
        stops["stop_lon"],
        errors="coerce"
    )

    stops = stops.dropna(
        subset=["stop_lat", "stop_lon"]
    ).copy()

    stops["routes_serving_stop"] = ""

    if (
        not trips.empty
        and not routes.empty
        and not stop_times.empty
        and {"trip_id", "route_id"}.issubset(trips.columns)
        and "route_id" in routes.columns
        and {"trip_id", "stop_id"}.issubset(stop_times.columns)
    ):

        route_cols = [
            col
            for col in [
                "route_id",
                "route_short_name",
                "route_long_name"
            ]
            if col in routes.columns
        ]

        trip_routes = trips[
            ["trip_id", "route_id"]
        ].merge(
            routes[route_cols].drop_duplicates("route_id"),
            on="route_id",
            how="left",
        )

        if "route_short_name" in trip_routes:

            short_name = (
                trip_routes["route_short_name"]
                .fillna("")
                .str.strip()
            )

        else:

            short_name = trip_routes["route_id"].fillna("")

        if "route_long_name" in trip_routes:

            long_name = (
                trip_routes["route_long_name"]
                .fillna("")
                .str.strip()
            )

        else:

            long_name = pd.Series(
                "",
                index=trip_routes.index
            )

        trip_routes["route_label"] = (
            short_name.where(
                short_name.ne(""),
                trip_routes["route_id"].fillna("")
            )
            + " "
            + long_name
        ).str.strip()

        stop_routes = (
            stop_times[["trip_id", "stop_id"]]
            .drop_duplicates()
            .merge(
                trip_routes[
                    ["trip_id", "route_label"]
                ].drop_duplicates(),
                on="trip_id",
                how="left",
            )
            .dropna(subset=["route_label"])
            .groupby("stop_id")["route_label"]
            .apply(
                lambda values: "; ".join(
                    sorted(set(values))
                )
            )
            .to_dict()
        )

        stops["routes_serving_stop"] = (
            stops["stop_id"]
            .map(stop_routes)
            .fillna("")
        )

    return stops[
        [
            "stop_name",
            "stop_lat",
            "stop_lon",
            "routes_serving_stop"
        ]
    ]


def nearest_transit_stop(
    lat: float,
    lon: float,
    stops: pd.DataFrame
) -> dict:

    """Return the closest GTFS stop and straight-line distance from a survey origin."""

    if stops.empty:

        return {
            "nearest_stop_name": None,
            "nearest_stop_straight_line_miles": None,
            "nearest_stop_routes": None,
        }

    origin = {
        "lat": lat,
        "lon": lon
    }

    distances = stops.apply(
        lambda stop: straight_line_miles(
            origin,
            {
                "lat": float(stop["stop_lat"]),
                "lon": float(stop["stop_lon"])
            },
        ),
        axis=1,
    )

    nearest_index = distances.idxmin()
    nearest = stops.loc[nearest_index]

    return {
        "nearest_stop_name": str(nearest["stop_name"]),
        "nearest_stop_straight_line_miles": float(
            distances.loc[nearest_index]
        ),
        "nearest_stop_routes": str(
            nearest.get("routes_serving_stop", "")
        ),
    }


  
# 7. COMMUTER SURVEY — CACHED VALHALLA ROUTES
  

def read_json_cache(path: Path) -> dict:

    if not path.exists():
        return {}

    try:
        return json.loads(
            path.read_text(encoding="utf-8")
        )

    except (OSError, json.JSONDecodeError):
        return {}


def write_json_cache(
    path: Path,
    cache: dict
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(cache, indent=2),
        encoding="utf-8"
    )

    temporary.replace(path)


def commuter_valhalla_route(
    lat: float,
    lon: float,
    costing: str,
    cache: dict,
    cache_path: Path,
) -> dict:

    key = (
        f"{coordinate_key(lat, lon)}|{costing}|"
        f"{LIBRARY_LAT:.6f},{LIBRARY_LON:.6f}"
    )

    if key in cache:
        return cache[key]

    origin = {
        "lat": lat,
        "lon": lon
    }

    destination = {
        "lat": LIBRARY_LAT,
        "lon": LIBRARY_LON
    }

    try:

        result = valhalla_route(
            origin,
            destination,
            costing
        )

        summary = summarize_route(result)

        route_result = {
            "status": "ok",
            "route_miles": summary["distance_miles"],
            "time_minutes": summary["time_minutes"],
            "error": None,
        }

    except Exception as error:

        route_result = {
            "status": "error",
            "route_miles": None,
            "time_minutes": None,
            "error": str(error)[:300],
        }

    cache[key] = route_result

    write_json_cache(
        cache_path,
        cache
    )

    time.sleep(VALHALLA_DELAY_SECONDS)

    return route_result


def calculate_commuter_metrics(
    survey: pd.DataFrame,
    stops: pd.DataFrame,
    progress_callback=None
) -> pd.DataFrame:

    cache_path = (
        OUTPUT_DIR
        / "routing_cache"
        / "valhalla_routes.json"
    )

    cache = read_json_cache(cache_path)

    valid = survey.loc[
        survey["_coordinate_valid"]
    ]

    unique_origins = (
        valid[
            ["_latitude", "_longitude"]
        ]
        .drop_duplicates()
        .sort_values(
            ["_latitude", "_longitude"]
        )
        .reset_index(drop=True)
    )

    results_by_coordinate = {}

    total = len(unique_origins)

    for index, (lat, lon) in enumerate(
        unique_origins[
            ["_latitude", "_longitude"]
        ].itertuples(
            index=False,
            name=None
        ),
        start=1,
    ):

        lat = float(lat)
        lon = float(lon)

        coordinate = coordinate_key(
            lat,
            lon
        )

        row_metrics = {}

        for costing, prefix in (
            ("pedestrian", "walk"),
            ("bicycle", "bike"),
            ("auto", "drive"),
        ):

            route = commuter_valhalla_route(
                lat,
                lon,
                costing,
                cache,
                cache_path
            )

            row_metrics[
                f"{prefix}_route_status"
            ] = route["status"]

            row_metrics[
                f"{prefix}_route_miles"
            ] = route["route_miles"]

            row_metrics[
                f"{prefix}_time_minutes"
            ] = route["time_minutes"]

            row_metrics[
                f"{prefix}_route_error"
            ] = route["error"]

        row_metrics.update(
            nearest_transit_stop(
                lat,
                lon,
                stops
            )
        )

        results_by_coordinate[coordinate] = row_metrics

        if progress_callback is not None:

            progress_callback(
                index / max(total, 1)
            )

    metric_rows = [
        {
            "_coordinate_key": key,
            **value
        }
        for key, value in results_by_coordinate.items()
    ]

    metrics = pd.DataFrame(metric_rows)

    enriched = survey.copy()

    enriched["_coordinate_key"] = None

    valid_mask = enriched["_coordinate_valid"]

    enriched.loc[
        valid_mask,
        "_coordinate_key"
    ] = enriched.loc[
        valid_mask,
        ["_latitude", "_longitude"]
    ].apply(
        lambda row: coordinate_key(
            row["_latitude"],
            row["_longitude"]
        ),
        axis=1,
    )

    if metrics.empty:

        for column in [
            "walk_route_status",
            "walk_route_miles",
            "walk_time_minutes",
            "bike_route_status",
            "bike_route_miles",
            "bike_time_minutes",
            "drive_route_status",
            "drive_route_miles",
            "drive_time_minutes",
            "nearest_stop_name",
            "nearest_stop_straight_line_miles",
            "nearest_stop_routes",
        ]:

            enriched[column] = None

        return enriched

    enriched = enriched.merge(
        metrics,
        on="_coordinate_key",
        how="left",
        validate="many_to_one",
    )

    return enriched


  
# 8. COMMUTER SURVEY — EXACTLY THREE HOVER SECTIONS
  

def build_commuter_tooltip(row: pd.Series) -> str:

    """Construct an HTML tooltip containing only the requested information."""

    return f"""
    <div style="
        width:320px;max-width:320px;
        font-family:Arial,sans-serif;font-size:12px;
        line-height:1.5;white-space:normal;color:#222;
    ">

      <div style="
          font-size:14px;font-weight:bold;
          border-bottom:1px solid #777;
          padding-bottom:5px;margin-bottom:7px;
      ">Geocode Location</div>

      <div>{html_value(row.get('_geocode_location'))}</div>

      <div style="margin-top:9px;font-weight:bold;">
        Valhalla Network Routes
      </div>

      <div>Walking:
        {format_metric(row.get('walk_route_miles'), 2, ' mi')} ·
        {format_metric(row.get('walk_time_minutes'), 1, ' min')}
      </div>

      <div>Bicycling:
        {format_metric(row.get('bike_route_miles'), 2, ' mi')} ·
        {format_metric(row.get('bike_time_minutes'), 1, ' min')}
      </div>

      <div>Driving:
        {format_metric(row.get('drive_route_miles'), 2, ' mi')} ·
        {format_metric(row.get('drive_time_minutes'), 1, ' min')}
      </div>

      <div style="margin-top:9px;font-weight:bold;">
        Nearest HTA Transit Stop
      </div>

      <div>{html_value(row.get('nearest_stop_name'))}</div>

      <div>Stop distance (straight-line):
        {format_metric(row.get('nearest_stop_straight_line_miles'), 2, ' mi')}
      </div>

      <div>Routes serving stop:
        {html_value(row.get('nearest_stop_routes'))}
      </div>

    </div>
    """


  
# 9. COMMUTER SURVEY — FOLIUM MAP AND EXPORTS
  

  
# 8A. OPTIONAL RESPONDER-POPULATION LOCATIONS
  

POPULATION_ROLE_COLORS = {
    "Student": "#2878B5",
    "Staff/Admin": "#F28E2B",
    "Faculty": "#2E8B57",
    "Other": "#808080",
}

POPULATION_REGION_COLORS = {
    "NorCal": "#2E8B57",
    "SanDiego": "#2878B5",
    "LA": "#D62728",
    "OutOfState": "#8A2BE2",
    "BayArea": "#F28E2B",
    "Unknown": "#808080",
}


def _clean_population_text(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().replace("", pd.NA)


def _standardize_population_role(value: Any) -> str:
    if pd.isna(value):
        return "Other"
    value = str(value).strip().lower()
    if "student" in value:
        return "Student"
    if "faculty" in value or "professor" in value:
        return "Faculty"
    if "staff" in value or "admin" in value or "administrator" in value:
        return "Staff/Admin"
    return "Other"


def _standardize_population_region(value: Any) -> str:
    if pd.isna(value):
        return "Unknown"
    mapping = {
        "norcal": "NorCal",
        "northern california": "NorCal",
        "north california": "NorCal",
        "sandiego": "SanDiego",
        "san diego": "SanDiego",
        "la": "LA",
        "los angeles": "LA",
        "outofstate": "OutOfState",
        "out of state": "OutOfState",
        "bayarea": "BayArea",
        "bay area": "BayArea",
    }
    return mapping.get(str(value).strip().lower(), "Unknown")


def _population_location_query(row: pd.Series) -> str | None:
    city, state, zipcode = row.get("current_city"), row.get("current_state"), row.get("current_zip")
    if POPULATION_LOCATION_LEVEL == "address":
        parts = [row.get("current_street"), city, state, zipcode, "USA"]
    elif pd.notna(zipcode):
        parts = [city, state, zipcode, "USA"]
    else:
        parts = [city, state, "USA"]
    parts = [str(x).strip() for x in parts if pd.notna(x) and str(x).strip()]
    return ", ".join(parts) if len(parts) > 1 else None


def load_responder_population_locations(
    csv_path: str,
    cache_path: str,
    location_level: str = "zip",
) -> tuple[pd.DataFrame, dict]:
    """Clean, aggregate and geocode responder locations, reusing a disk cache."""
    source = Path(csv_path)
    if not source.is_file():
        raise FileNotFoundError(
            "Responder-location data file was not found at the configured path: "
            f"{source}. Check POPULATION_RESPONDERS_CSV near the top of the script."
        )

    df = pd.read_csv(
        source,
        dtype={
            "current_zip": "string",
            "current_state": "string",
            "current_city": "string",
            "current_street": "string",
            "permanent_region": "string",
            "role": "string",
        },
        low_memory=False,
    )
    required = ["pop_id", "role", "current_street", "current_city", "current_state", "current_zip", "permanent_region"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Responder-location CSV is missing required columns: {missing}")

    for column in ["current_street", "current_city", "current_state", "current_zip", "role", "permanent_region"]:
        df[column] = _clean_population_text(df[column])

    zip_digits = df["current_zip"].str.replace(r"\.0$", "", regex=True).str.strip()
    df["current_zip"] = zip_digits.str.extract(r"^(\d{5})(?:-\d{4})?$", expand=False)
    df["map_role"] = df["role"].apply(_standardize_population_role)
    df["map_region"] = df["permanent_region"].apply(_standardize_population_region)

    # Keep the source script's ZIP/city/state aggregation approach by default.
    df["location_query"] = df.apply(_population_location_query, axis=1)
    df = df[df["location_query"].notna()].copy()
    grouped = (
        df.groupby(["location_query", "map_role", "map_region"], dropna=False)
        .agg(
            population_count=("pop_id", "size"),
            current_city=("current_city", "first"),
            current_state=("current_state", "first"),
            current_zip=("current_zip", "first"),
        )
        .reset_index()
    )

    cache_file = Path(cache_path)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    if cache_file.exists():
        cached = pd.read_csv(cache_file, dtype={"location_query": "string"})
    else:
        cached = pd.DataFrame(columns=["location_query", "latitude", "longitude"])
    cache: dict[str, tuple[float, float]] = {}
    for item in cached.to_dict(orient="records"):
        lat, lon = safe_float(item.get("latitude")), safe_float(item.get("longitude"))
        if lat is not None and lon is not None:
            cache[str(item["location_query"])] = (lat, lon)

    unique_locations = grouped["location_query"].dropna().unique().tolist()
    missing_locations = [location for location in unique_locations if location not in cache]
    if missing_locations:
        geolocator = ArcGIS(timeout=20)
        geocode = RateLimiter(
            geolocator.geocode,
            min_delay_seconds=1.0,
            max_retries=2,
            error_wait_seconds=5.0,
            swallow_exceptions=True,
        )
        for location in missing_locations:
            try:
                result = geocode(location)
                if result:
                    cache[location] = (float(result.latitude), float(result.longitude))
            except Exception:
                # Keep unmatched locations out of the map; the summary reports them.
                continue

        cache_rows = [
            {"location_query": key, "latitude": value[0], "longitude": value[1]}
            for key, value in cache.items()
        ]
        pd.DataFrame(cache_rows).to_csv(cache_file, index=False)

    grouped["latitude"] = grouped["location_query"].map(lambda key: cache.get(key, (None, None))[0])
    grouped["longitude"] = grouped["location_query"].map(lambda key: cache.get(key, (None, None))[1])
    mapped = grouped.dropna(subset=["latitude", "longitude"]).copy()
    unmatched = grouped[grouped["latitude"].isna() | grouped["longitude"].isna()].copy()

    summary = (
        mapped.groupby(["current_city", "current_state", "current_zip"], dropna=False)
        .agg(
            total_population=("population_count", "sum"),
            unique_role_region_combinations=("population_count", "size"),
        )
        .reset_index()
        .sort_values("total_population", ascending=False)
    )
    summary.to_csv(OUTPUT_DIR / "population_location_summary.csv", index=False)

    stats = {
        "source_records": int(len(df)),
        "aggregated_markers": int(len(grouped)),
        "mapped_markers": int(len(mapped)),
        "records_mapped": int(mapped["population_count"].sum()),
        "unmatched_markers": int(len(unmatched)),
        "unmatched_records": int(unmatched["population_count"].sum()) if not unmatched.empty else 0,
        "location_level": location_level,
    }
    return mapped, stats


def add_responder_population_layer(map_object: folium.Map, population: pd.DataFrame) -> None:
    """Add aggregated responder locations as a separate, switchable map layer."""
    population_group = folium.FeatureGroup(
        name="Where Survey Responders Live",
        overlay=True,
        control=True,
        show=True,
    )
    cluster = MarkerCluster(
        name="Responder Locations",
        options={
            "maxClusterRadius": 35,
            "spiderfyOnMaxZoom": True,
            "showCoverageOnHover": False,
            "zoomToBoundsOnClick": True,
        },
    ).add_to(population_group)

    for _, row in population.iterrows():
        role = str(row.get("map_role", "Other"))
        region = str(row.get("map_region", "Unknown"))
        color = POPULATION_REGION_COLORS.get(region, "#808080")
        shape = {"Student": "50%", "Staff/Admin": "2px", "Faculty": "0"}.get(role, "50%")
        count = int(row.get("population_count", 0))
        radius = min(18, max(6, 5 + 2.5 * math.log1p(max(count, 0))))
        size = radius * 2
        if role == "Faculty":
            shape_css = "clip-path:polygon(50% 0%,0% 100%,100% 100%);border:none;"
        elif role == "Staff/Admin":
            shape_css = "border-radius:2px;"
        else:
            shape_css = "border-radius:50%;"
        marker_html = (
            f'<div style="width:{size}px;height:{size}px;background:{color};'
            f'border:2px solid white;box-shadow:0 1px 4px rgba(0,0,0,.5);{shape_css}"></div>'
        )
        city = html_value(row.get("current_city"))
        state = html_value(row.get("current_state"))
        zipcode = html_value(row.get("current_zip"))
        popup = f"""
        <div style="font-family:Arial;width:230px;">
          <h4 style="margin-bottom:8px;">Survey Responder Location</h4>
          <b>Current City:</b> {city}<br>
          <b>State:</b> {state}<br>
          <b>ZIP Code:</b> {zipcode}<hr>
          <b>Role:</b> {html.escape(role)}<br>
          <b>Permanent Region:</b> {html.escape(region)}<hr>
          <b>Responders represented:</b> {count:,}
        </div>
        """
        folium.Marker(
            location=[float(row["latitude"]), float(row["longitude"])],
            icon=folium.DivIcon(
                html=marker_html,
                icon_size=(40, 40),
                icon_anchor=(20, 20),
            ),
            popup=folium.Popup(popup, max_width=300),
            tooltip=f"{html.escape(role)} | {html.escape(region)} | Responders: {count:,}",
        ).add_to(cluster)

    population_group.add_to(map_object)

    legend = """
    <div style="position:fixed;bottom:24px;right:24px;z-index:9998;background:white;
      border:1px solid #777;border-radius:6px;padding:10px 12px;font:12px Arial;
      box-shadow:0 1px 5px rgba(0,0,0,.25);">
      <b>Responder layer</b><br>
      Marker shape = role (circle: Student; square: Staff/Admin; triangle: Faculty)<br>
      Marker color = permanent region<br>
      Marker size = number of responders represented
    </div>
    """
    map_object.get_root().html.add_child(folium.Element(legend))


def build_commuter_folium_map(
    enriched: pd.DataFrame,
    responder_population: pd.DataFrame | None = None,
) -> folium.Map:

    """Build the interactive survey map. No origin-to-library lines are drawn."""

    map_object = folium.Map(
        location=[40.8665, -124.0828],
        zoom_start=11,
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

    folium.Marker(
        location=[
            LIBRARY_LAT,
            LIBRARY_LON
        ],
        tooltip=DESTINATION_NAME,
        popup=folium.Popup(
            f"<b>{html.escape(DESTINATION_NAME)}</b>",
            max_width=300,
        ),
        icon=folium.Icon(
            color="red",
            icon="book",
            prefix="fa"
        ),
    ).add_to(map_object)

    folium.Circle(
        location=[
            LIBRARY_LAT,
            LIBRARY_LON
        ],
        radius=LIBRARY_BUFFER_METERS,
        color="red",
        weight=2,
        fill=True,
        fill_color="red",
        fill_opacity=0.10,
        tooltip="0.5-mile buffer around the library",
    ).add_to(map_object)

    cluster = MarkerCluster(
        name="Commuter Survey Origins",
        disableClusteringAtZoom=12,
    ).add_to(map_object)

    valid_rows = enriched.loc[
        enriched["_coordinate_valid"]
    ]

    for _, row in valid_rows.iterrows():

        folium.Marker(
            location=[
                float(row["_latitude"]),
                float(row["_longitude"])
            ],
            icon=folium.Icon(
                color="blue",
                icon="bus",
                prefix="fa"
            ),
            tooltip=folium.Tooltip(
                build_commuter_tooltip(row),
                sticky=True,
                parse_html=True,
            ),
        ).add_to(cluster)

    # Optional overlay: aggregated current locations of survey responders.
    if responder_population is not None and not responder_population.empty:
        add_responder_population_layer(map_object, responder_population)

    folium.LayerControl(
        collapsed=False
    ).add_to(map_object)

    if not valid_rows.empty:

        bounds = [
            [
                float(valid_rows["_latitude"].min()),
                float(valid_rows["_longitude"].min()),
            ],
            [
                float(valid_rows["_latitude"].max()),
                float(valid_rows["_longitude"].max()),
            ],
            [LIBRARY_LAT, LIBRARY_LON],
        ]

        # When the optional responder layer is enabled, include its full
        # geographic extent so distant ZIP-code clusters are not off-screen.
        if responder_population is not None and not responder_population.empty:
            bounds.extend([
                [
                    float(responder_population["latitude"].min()),
                    float(responder_population["longitude"].min()),
                ],
                [
                    float(responder_population["latitude"].max()),
                    float(responder_population["longitude"].max()),
                ],
            ])

        map_object.fit_bounds(
            bounds,
            padding=(25, 25)
        )

    return map_object


def export_commuter_csv(
    enriched: pd.DataFrame
) -> bytes:

    """Export source columns plus calculated routing/stop fields."""

    output = enriched.copy()

    output = output.drop(
        columns=[
            "_latitude",
            "_longitude",
            "_coordinate_valid",
            "_coordinate_key"
        ],
        errors="ignore",
    )

    return output.to_csv(
        index=False
    ).encode("utf-8")


  
# 10. STREAMLIT INTERFACE
  

tab_helper, tab_commuter = st.tabs([
    "Campus Living Decision Helper",
    "Commuter Survey Map",
])


  
# TAB 1 — ORIGINAL CAMPUS LIVING DECISION HELPER
  

with tab_helper:

    st.header("Nearby Places and Travel Times")

    st.write(
        "Use this dashboard to explore how your potential living location, "
        "nearby destinations, and travel options could fit your student life. "
        "It is a starting point for your own decision, not a universal "
        "recommendation about whether to bring a car."
    )

    with st.expander("How to use this page"):
        st.markdown(
            "1. Enter your current or potential address in the sidebar.\n"
            "2. Choose a destination category and search radius, then select "
            "**Find destinations**.\n"
            "3. Choose a place and travel mode to see a modeled route and "
            "estimated travel time.\n"
            "4. Consider how often you expect to make these trips, your "
            "schedule, budget, and transportation needs."
        )

    st.sidebar.markdown(
        "## Input your home / potential home address"
    )

    with st.sidebar.form("places_search"):

        origin_address = st.text_input(
            "Home or potential home address",
            placeholder="Street number, street name, city, state, ZIP",
        )

        category = st.selectbox(
            "Where would you like to go?",
            [
                "Campus",
                "Supermarkets",
                "Department stores",
                "Gas stations"
            ],
        )

        radius = st.selectbox(
            "Search radius",
            [1, 3, 5, 10, 15, 25],
            index=2,
            format_func=lambda miles: f"{miles} miles",
        )

        search_submitted = st.form_submit_button(
            "Find destinations"
        )

    st.caption(
        "Search results help you explore access from your chosen address. "
        "The saved destination directory may not include every business or "
        "service in the area."
    )

    if search_submitted:

        st.session_state.pop(
            "places_search_result",
            None
        )

        if not origin_address.strip():

            st.warning(
                "Please enter your starting address."
            )

        else:

            try:

                with st.spinner(
                    "Finding your location and destinations..."
                ):

                    origin, matched_origin = geocode_address(
                        origin_address.strip()
                    )

                    if category == "Campus":

                        campus, _ = geocode_address(
                            "1 Harpst Street, Arcata, CA 95521"
                        )

                        places = [{
                            "id": "campus",
                            "name": "Cal Poly Humboldt",
                            "lat": campus["lat"],
                            "lon": campus["lon"],
                        }]

                    elif category == "Supermarkets":

                        places = find_supermarkets(
                            origin["lat"],
                            origin["lon"],
                            radius
                        )

                    elif category == "Department stores":

                        places = find_department_stores(
                            origin["lat"],
                            origin["lon"],
                            radius
                        )

                    elif category == "Gas stations":

                        places = find_gas_stations(
                            origin["lat"],
                            origin["lon"],
                            radius
                        )

                    else:

                        raise ValueError(
                            f"Unknown destination category: {category}"
                        )

                    st.session_state["places_search_result"] = {
                        "origin": origin,
                        "matched_origin": matched_origin,
                        "places": places,
                        "category": category,
                    }

                    st.session_state.pop(
                        "selected_place_index",
                        None
                    )

            except requests.RequestException as error:

                st.error(
                    f"The location search failed: {error}"
                )

            except (KeyError, TypeError) as error:

                st.error(
                    f"The location service returned unexpected data: {error}"
                )

            except ValueError as error:

                st.error(str(error))

    search = st.session_state.get(
        "places_search_result"
    )

    if search:

        st.write(
            f"**Starting from:** {search['matched_origin']}"
        )

        places = search["places"]

        if not places:

            st.info(
                "No destinations in our saved directory are within this "
                "radius. Try a larger search radius."
            )

        else:

            def destination_label(index: int) -> str:

                place = places[index]

                if search["category"] == "Campus":
                    return place["name"]

                distance = place["straight_line_miles"]

                return (
                    f"{place['name']} — "
                    f"{distance:.2f} miles straight-line"
                )

            selected_index = st.selectbox(
                "Choose a destination",
                options=list(range(len(places))),
                format_func=destination_label,
                key="selected_place_index",
            )

            travel_mode = st.selectbox(
                "Travel mode",
                ["Walking", "Biking", "Driving"],
            )

            if search["category"] != "Campus":

                st.caption(
                    "Results come from the saved Humboldt destination "
                    "directory, ordered by straight-line distance. The "
                    "directory may not include every store. Route distance "
                    "and travel time may differ."
                )

            if st.button("Calculate travel time"):

                selected_place = places[selected_index]

                destination = {
                    "lat": selected_place["lat"],
                    "lon": selected_place["lon"],
                }

                costing_options = {
                    "Walking": "pedestrian",
                    "Biking": "bicycle",
                    "Driving": "auto",
                }

                try:

                    with st.spinner(
                        "Calculating your route..."
                    ):

                        result = valhalla_route(
                            search["origin"],
                            destination,
                            costing=costing_options[travel_mode],
                        )

                        summary = summarize_route(result)

                    st.write(
                        f"**Destination:** {selected_place['name']}"
                    )

                    col1, col2 = st.columns(2)

                    col1.metric(
                        f"Estimated {travel_mode.lower()} time",
                        f"{summary['time_minutes']:.1f} minutes",
                    )

                    col2.metric(
                        "Route distance",
                        f"{summary['distance_miles']:.2f} miles",
                    )

                    st.subheader("Your route")

                    show_route_map(
                        result,
                        search["origin"],
                        destination,
                        selected_place["name"],
                    )

                except requests.RequestException as error:

                    st.error(
                        f"The routing request failed: {error}"
                    )

                except (KeyError, TypeError, ValueError) as error:

                    st.error(
                        f"The service did not return a usable route: {error}"
                    )

    st.divider()

    st.page_link(
        "https://www.kbb.com/new-cars/total-cost-of-ownership/",
        label="Car Ownership Calculator",
        icon="🚗",
    )

    st.page_link(
        "https://gsp.humboldt.edu/websites/ComuterCostCalculator/",
        label="Commuter Cost Calculator",
        icon="💰",
    )

    st.caption(
        "These calculators can help you compare possible transportation "
        "costs. Car expenses can include more than fuel, such as insurance, "
        "maintenance, parking, and registration. Your actual costs depend "
        "on your vehicle, travel habits, and circumstances."
    )
    
# How people commute from each city
st.write("## How do people commute from your city?")
def load_commuter_survey():
    survey_path = (
        Path(__file__).resolve().parent
        / "processed"
        / "commuter_survey_v1.csv"
    )
    return pd.read_csv(survey_path)


try:
    survey = load_commuter_survey()
except FileNotFoundError:
    st.error("Missing processed/commuter_survey_v1.csv.")
    survey = None

if survey is not None:
    modes = ["Bus", "Drive", "Walk"]
    three_modes = survey[survey["mode_primary"].isin(modes)]
    
    survey_cities = {
        city.casefold(): city for city in three_modes["city"].dropna().unique()
    }
    chosen_city = None

    if not search:
        st.info("Enter your address in the sidebar to see how people commute from your city.")
    else:
        address_parts = [part.strip() for part in search["matched_origin"].split(",")]
        typed_city = address_parts[-3] if len(address_parts) >= 3 else ""
        chosen_city = survey_cities.get(typed_city.casefold())

        if chosen_city is None:
            st.info(
                f"We don't have commuter survey data for {typed_city.title() or 'that address'}. "
                f"Survey cities: {', '.join(sorted(survey_cities.values()))}."
            )

    if chosen_city:
        city_rows = three_modes[three_modes["city"] == chosen_city]
        shares = (
            city_rows["mode_primary"]
            .value_counts(normalize=True)
            .reindex(modes, fill_value=0)
            * 100
        )

        fig, ax = plt.subplots(figsize=(4, 2.5))
        ax.bar(shares.index, shares.values)
        ax.set_title(f"{chosen_city}: primary commute mode", fontsize=9)
        ax.set_ylabel("% of responses", fontsize=8)
        ax.set_ylim(0, 100)
        ax.tick_params(labelsize=8)
        ax.bar_label(ax.containers[0], fmt="%.0f%%", fontsize=8)
        plt.tight_layout()

        chart_col, _ = st.columns([1, 1])
        with chart_col:
            st.pyplot(fig)
        plt.close(fig)

        st.caption(
            f"Based on {len(city_rows):,} survey responses from {chosen_city} "
            "whose primary mode was bus, drive, or walk."
        )

    st.write("## Do you plan to live on campus?")

    response = st.radio(
        "Select your answer:",
        ["Yes", "No"],
        index=None,
        horizontal=True,
        key="live_on_campus_response",
    )

    np.random.seed(42)

    commuting_times = np.random.normal(
        25,
        10,
        100
    )

    commuting_times = np.clip(
        commuting_times,
        5,
        60
    )

    if response == "Yes":

        st.success(
            "Good! You don't need to bring a car."
        )

    elif response == "No":

        st.write("### Commuting Times Analysis")

        avg_commute = float(
            np.mean(commuting_times)
        )

        fig, ax = plt.subplots(
            figsize=(10, 6)
        )

        ax.hist(
            commuting_times,
            bins=20,
            edgecolor="black",
            alpha=0.7,
            color="steelblue",
        )

        ax.axvline(
            avg_commute,
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Average: {avg_commute:.1f} minutes",
        )

        ax.set_xlabel(
            "Commuting Time (minutes)",
            fontsize=12
        )

        ax.set_ylabel(
            "Frequency",
            fontsize=12
        )

        ax.set_title(
            "Distribution of Simulated Commuting Times",
            fontsize=14,
            fontweight="bold",
        )

        ax.legend()
        ax.grid(alpha=0.3)

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        st.write(
            f"**Average commuting time:** {avg_commute:.1f} minutes"
        )

    else:

        st.info(
            "Please select an answer above."
        )


  
# TAB 2 — INTEGRATED COMMUTER SURVEY MAP
  

with tab_commuter:

    st.header(
        "Commuter Survey Accessibility Map"
    )

    st.write(
        "Explore survey-origin locations. Hover over a blue bus marker to "
        "view its geocode location, Valhalla network routes, and nearest "
        "HTA transit stop."
    )

    # -------------------------------------------------------------------------
    # SINGLE USER ACTION
    # No CSV uploader.
    # No configuration expander.
    # No visible file paths or data configuration.
    # -------------------------------------------------------------------------

    if st.button(
        "Load and calculate commuter survey map",
        type="primary"
    ):

        # Clear previous results so an unsuccessful reload
        # cannot leave an outdated map visible.

        st.session_state.pop(
            "commuter_enriched_data",
            None
        )

        try:

            # STEP 1 — LOAD SURVEY CSV

            with st.spinner(
                "Loading commuter survey records..."
            ):

                survey_data = load_survey_dataframe()

            valid_count = int(
                survey_data["_coordinate_valid"].sum()
            )

            st.info(
                f"Loaded {len(survey_data):,} survey records; "
                f"{valid_count:,} have valid coordinates."
            )

            if valid_count == 0:

                st.error(
                    "No valid latitude/longitude records were found."
                )

            else:

                # STEP 2 — LOAD HTA GTFS

                gtfs_status = st.empty()

                try:

                    with st.spinner(
                        "Loading HTA GTFS stop and route data..."
                    ):

                        gtfs_stops = load_gtfs_stops_cached(
                            str(GTFS_LOCAL_PATH),
                            str(GTFS_LOCAL_ZIP),
                        )

                    gtfs_status.success(
                        f"Loaded {len(gtfs_stops):,} HTA GTFS stops."
                    )

                except Exception as gtfs_error:

                    gtfs_stops = pd.DataFrame(
                        columns=[
                            "stop_name",
                            "stop_lat",
                            "stop_lon",
                            "routes_serving_stop",
                        ]
                    )

                    gtfs_status.warning(
                        "HTA GTFS could not be loaded. The map and Valhalla "
                        "routes can still be generated, but nearest-stop "
                        "details will be unavailable. "
                        f"Details: {gtfs_error}"
                    )

                # STEP 3 — CALCULATE ROUTING METRICS

                progress = st.progress(
                    0,
                    text="Calculating route metrics..."
                )

                enriched = calculate_commuter_metrics(
                    survey_data,
                    gtfs_stops,
                    progress_callback=lambda value: progress.progress(
                        min(value, 1.0),
                        text=(
                            "Calculating unique survey origins: "
                            f"{value:.0%}"
                        ),
                    ),
                )

                progress.empty()

                # STEP 4 — SAVE RESULTS TO SESSION STATE

                st.session_state[
                    "commuter_enriched_data"
                ] = enriched

                st.success(
                    "Commuter survey calculations completed."
                )

        except Exception as error:

            st.error(
                f"Could not build the commuter survey map: {error}"
            )

    # -------------------------------------------------------------------------
    # DISPLAY MAP ONLY AFTER THE BUTTON HAS SUCCESSFULLY LOADED THE DATA
    # -------------------------------------------------------------------------

    enriched_data = st.session_state.get(
        "commuter_enriched_data"
    )

    if enriched_data is not None:

        st.markdown("### Additional map layer")
        st.write(
            "The optional layer summarizes approximate respondent locations "
            "at ZIP-code or city level. It does not display individual home "
            "addresses."
        )
        show_responder_origins = st.checkbox(
            "Show where survey responders live",
            value=False,
            key="show_responder_population_layer",
            help=(
                "Adds ZIP/city-level aggregated responder locations to the same map. "
                "The layer can also be switched off using the map's Layer Control."
            ),
        )

        responder_population = None
        if show_responder_origins:
            try:
                with st.spinner(
                    "Preparing aggregated responder locations (first run may geocode ZIP codes)..."
                ):
                    responder_population, population_stats = load_responder_population_locations(
                        str(POPULATION_RESPONDERS_CSV),
                        str(POPULATION_GEOCODE_CACHE),
                        POPULATION_LOCATION_LEVEL,
                    )
                st.success(
                    f"Responder locations added: {population_stats['records_mapped']:,} "
                    f"records represented across {population_stats['mapped_markers']:,} "
                    f"aggregated map markers."
                )
                if population_stats["unmatched_markers"]:
                    st.warning(
                        f"{population_stats['unmatched_markers']:,} aggregated locations "
                        "could not be geocoded and are not shown on the map."
                    )
            except Exception as population_error:
                st.error(
                    "The responder-location layer could not be loaded. "
                    f"The commuter survey map remains available. Details: {population_error}"
                )

    enriched_data = st.session_state.get(
        "commuter_enriched_data"
    )

    if enriched_data is not None:

        # STEP 5 — DISPLAY INTERACTIVE FOLIUM MAP

        st.subheader(
            "Interactive commuter survey map"
        )

        commuter_map = build_commuter_folium_map(
            enriched_data,
            responder_population=responder_population,
        )

        st_folium(
            commuter_map,
            use_container_width=True,
            height=650,
            returned_objects=[],
            key="commuter_survey_folium_map",
        )

        # STEP 6 — EXPORT ENRICHED CSV

        csv_bytes = export_commuter_csv(
            enriched_data
        )

        st.download_button(
            "Download enriched commuter survey CSV",
            data=csv_bytes,
            file_name="commuter_survey_routing_enriched.csv",
            mime="text/csv",
            key="download_commuter_csv",
        )

        # STEP 7 — SAVE LOCAL OUTPUTS

        try:

            OUTPUT_DIR.mkdir(
                parents=True,
                exist_ok=True
            )

            csv_path = (
                OUTPUT_DIR
                / "commuter_survey_routing_enriched.csv"
            )

            html_path = (
                OUTPUT_DIR
                / "commuter_survey_interactive_routing_map.html"
            )

            csv_path.write_bytes(
                csv_bytes
            )

            commuter_map.save(
                str(html_path)
            )

            st.caption(
                f"Enriched CSV saved locally: {csv_path}"
            )

            st.caption(
                f"Interactive Folium HTML saved locally: {html_path}"
            )

            html_bytes = html_path.read_bytes()

            st.download_button(
                "Download standalone interactive HTML map",
                data=html_bytes,
                file_name="commuter_survey_interactive_routing_map.html",
                mime="text/html",
                key="download_commuter_html",
            )

        except OSError as error:

            st.warning(
                "The map is displayed in Streamlit, but local export failed: "
                f"{error}"
            )

        # STEP 8 — MAP METHODOLOGY

        st.caption(
            "Tooltip contents are restricted to the three requested sections. "
            "The nearest-stop distance is straight-line distance from the "
            "survey origin to the stop. Valhalla route metrics are network "
            "distances and estimated travel times from the origin to the "
            "configured library destination. The optional responder layer uses "
            "aggregated ZIP/city-level locations, not individual home addresses. "
            "OTP and scheduled transit are not used."
        )
