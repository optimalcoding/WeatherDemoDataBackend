import asyncio
from datetime import datetime
from typing import Any, Dict, List
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
import httpx

app = FastAPI(
    title="Atmosphere Weather Backend",
    description="FastAPI weather aggregation proxy with surface & upper-air isobaric slices",
    version="1.1.0"
)

# Enable CORS for local testing and mobile clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

NWS_HEADERS = {
    "User-Agent": "(AtmosphereWeatherBFF, contact@atmosphereapp.internal)",
    "Accept": "application/geo+json"
}


@app.get("/")
def root():
    return {
        "status": "online",
        "service": "Atmosphere Weather BFF",
        "endpoints": [
            "/api/weather",
            "/api/atmosphere/levels",
            "/docs"
        ]
    }


@app.get("/api/weather")
async def get_weather(
    lat: float = Query(..., description="Latitude coordinate", ge=-90, le=90),
    lon: float = Query(..., description="Longitude coordinate", ge=-180, le=180)
):
    """
    Primary aggregation endpoint for live ASOS station conditions (e.g., KLAF, KEWR),
    local-time 48h meteogram, active watches/warnings, and RainViewer radar loop timestamps.
    """
    async with httpx.AsyncClient(timeout=12.0, follow_redirects=True) as client:
        points_url = f"https://api.weather.gov/points/{lat},{lon}"
        try:
            points_resp = await client.get(points_url, headers=NWS_HEADERS)
            if points_resp.status_code != 200:
                raise HTTPException(
                    status_code=points_resp.status_code,
                    detail=f"NWS Points lookup failed: {points_resp.text}"
                )
            points_data = points_resp.json()
        except httpx.RequestError as exc:
            raise HTTPException(status_code=502, detail=f"Failed to contact NWS API: {str(exc)}")

        props = points_data.get("properties", {})
        wfo = props.get("cwa")
        grid_x = props.get("gridX")
        grid_y = props.get("gridY")

        rel_loc = props.get("relativeLocation", {}).get("properties", {})
        city = rel_loc.get("city", "Unknown")
        state = rel_loc.get("state", "")
        location_display = f"{city}, {state}" if state else city

        hourly_url = props.get("forecastHourly") or f"https://api.weather.gov/gridpoints/{wfo}/{grid_x},{grid_y}/forecast/hourly"
        stations_url = props.get("observationStations") or f"https://api.weather.gov/gridpoints/{wfo}/{grid_x},{grid_y}/stations"
        alerts_url = f"https://api.weather.gov/alerts/active?point={lat},{lon}"
        radar_url = "https://api.rainviewer.com/public/weather-maps.json"

        hourly_res, stations_res, alerts_res, radar_res = await asyncio.gather(
            client.get(hourly_url, headers=NWS_HEADERS),
            client.get(stations_url, headers=NWS_HEADERS),
            client.get(alerts_url, headers=NWS_HEADERS),
            client.get(radar_url),
            return_exceptions=True
        )

        if isinstance(hourly_res, Exception) or hourly_res.status_code != 200:
            raise HTTPException(status_code=502, detail="Failed to fetch NWS hourly forecast.")

        hourly_periods = hourly_res.json().get("properties", {}).get("periods", [])

        # Check up to 3 nearby stations until we find one with active temp AND wind sensors
        obs_props = None
        if not isinstance(stations_res, Exception) and stations_res.status_code == 200:
            station_features = stations_res.json().get("features", [])
            for feat in station_features[:3]:
                station_id = feat.get("properties", {}).get("stationIdentifier")
                if station_id:
                    obs_url = f"https://api.weather.gov/stations/{station_id}/observations/latest"
                    obs_res = await client.get(obs_url, headers=NWS_HEADERS)
                    if obs_res.status_code == 200:
                        candidate = obs_res.json().get("properties", {})
                        if candidate.get("temperature", {}).get("value") is not None:
                            if obs_props is None:
                                obs_props = candidate
                            # Prefer the first station that also reports live wind
                            if candidate.get("windSpeed", {}).get("value") is not None:
                                obs_props = candidate
                                break

        active_alert = None
        if not isinstance(alerts_res, Exception) and alerts_res.status_code == 200:
            features = alerts_res.json().get("features", [])
            if features:
                active_alert = features[0].get("properties", {}).get("event")

        latest_radar_path = None
        if not isinstance(radar_res, Exception) and radar_res.status_code == 200:
            past_frames = radar_res.json().get("radar", {}).get("past", [])
            if past_frames:
                latest_radar_path = past_frames[-1].get("path")

        meteogram_points = parse_nws_hourly_periods(hourly_periods)
        fallback = meteogram_points[0] if meteogram_points else None

        obs_temp_c = obs_props.get("temperature", {}).get("value") if obs_props else None
        obs_dew_c = obs_props.get("dewpoint", {}).get("value") if obs_props else None
        obs_rh = obs_props.get("relativeHumidity", {}).get("value") if obs_props else None
        obs_wind_obj = obs_props.get("windSpeed", {}) if obs_props else {}
        obs_wind_val = obs_wind_obj.get("value")

        current_temp = (
            round((obs_temp_c * 9.0 / 5.0) + 32.0, 1)
            if obs_temp_c is not None
            else (fallback["tempF"] if fallback else 68.0)
        )
        current_dew = (
            round((obs_dew_c * 9.0 / 5.0) + 32.0, 1)
            if obs_dew_c is not None
            else (fallback["dewPointF"] if fallback else 55.0)
        )
        current_rh = (
            int(round(obs_rh))
            if obs_rh is not None
            else (fallback["relativeHumidity"] if fallback else 60)
        )

        if obs_wind_val is not None:
            unit_code = str(obs_wind_obj.get("unitCode", ""))
            if "m_s" in unit_code:
                current_wind = round(obs_wind_val * 2.23694, 1)
            elif "kn" in unit_code:
                current_wind = round(obs_wind_val * 1.15078, 1)
            else:
                current_wind = round(obs_wind_val * 0.621371, 1)
        else:
            # Missing anemometer reading -> fall back to hourly forecast wind, not 0.0
            current_wind = fallback["windSpeedMph"] if fallback else 0.0

        lcl_meters = calculate_lcl(current_temp, current_dew)

        obs_wind_dir = obs_props.get("windDirection", {}).get("value") if obs_props else None
        fallback_dir = hourly_periods[0].get("windDirection", "VRB") if hourly_periods else "VRB"

        if current_wind == 0.0:
            current_wind_dir = "Calm"
        elif obs_wind_val is not None and obs_wind_dir is not None:
            current_wind_dir = deg_to_compass(float(obs_wind_dir))
        else:
            current_wind_dir = fallback_dir

        return {
            "locationName": location_display,
            "cwa": wfo,
            "gridX": grid_x,
            "gridY": grid_y,
            "current": {
                "temperatureF": current_temp,
                "dewPointF": current_dew,
                "relativeHumidity": current_rh,
                "windSpeedMph": current_wind,
                "windDirection": current_wind_dir,
                "cloudBaseMeters": round(lcl_meters, 1)
            },
            "activeAlertHeadline": active_alert,
            "latestRadarPath": latest_radar_path,
            "hourlyMeteogram": meteogram_points
        }


@app.get("/api/atmosphere/levels")
async def get_atmospheric_levels(
    lat: float = Query(..., description="Latitude coordinate", ge=-90, le=90),
    lon: float = Query(..., description="Longitude coordinate", ge=-180, le=180)
):
    """
    Fetches multi-level atmospheric slices across mandatory millibar pressure altitudes
    (1000, 925, 850, 700, 500, 300, 250 hPa) for vertical soundings and wind shear calculation.
    """
    variables = [
        "temperature_1000hPa", "temperature_925hPa", "temperature_850hPa", "temperature_700hPa", "temperature_500hPa", "temperature_300hPa", "temperature_250hPa",
        "dewpoint_1000hPa", "dewpoint_925hPa", "dewpoint_850hPa", "dewpoint_700hPa", "dewpoint_500hPa", "dewpoint_300hPa", "dewpoint_250hPa",
        "windspeed_1000hPa", "windspeed_850hPa", "windspeed_700hPa", "windspeed_500hPa", "windspeed_250hPa",
        "winddirection_1000hPa", "winddirection_850hPa", "winddirection_700hPa", "winddirection_500hPa", "winddirection_250hPa",
        "geopotential_height_850hPa", "geopotential_height_500hPa", "geopotential_height_250hPa"
    ]

    query_str = ",".join(variables)
    open_meteo_url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
        f"&hourly={query_str}&forecast_days=2&timezone=auto"
    )

    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            resp = await client.get(open_meteo_url)
            if resp.status_code != 200:
                raise HTTPException(status_code=resp.status_code, detail="Open-Meteo isobaric query failed.")
            data = resp.json().get("hourly", {})
        except httpx.RequestError as exc:
            raise HTTPException(status_code=502, detail=f"Failed to contact isobaric model provider: {str(exc)}")

    levels = [1000, 925, 850, 700, 500, 300, 250]
    profile = []

    for lvl in levels:
        t_key = f"temperature_{lvl}hPa"
        td_key = f"dewpoint_{lvl}hPa"
        ws_key = f"windspeed_{lvl}hPa"
        wd_key = f"winddirection_{lvl}hPa"
        gh_key = f"geopotential_height_{lvl}hPa"

        temp_c = data.get(t_key, [None])[0]
        dew_c = data.get(td_key, [None])[0]
        wind_kmh = data.get(ws_key, [None])[0] if ws_key in data else None
        wind_dir = data.get(wd_key, [None])[0] if wd_key in data else None
        geo_m = data.get(gh_key, [None])[0] if gh_key in data else None

        profile.append({
            "pressureMbar": lvl,
            "tempC": temp_c,
            "tempF": round((temp_c * 9.0 / 5.0) + 32.0, 1) if temp_c is not None else None,
            "dewPointC": dew_c,
            "dewPointF": round((dew_c * 9.0 / 5.0) + 32.0, 1) if dew_c is not None else None,
            "windSpeedMph": round(wind_kmh * 0.621371, 1) if wind_kmh is not None else None,
            "windDirectionDeg": wind_dir,
            "geopotentialHeightMeters": geo_m
        })

    sfc_wind = profile[0].get("windSpeedMph") or 0.0
    mid_wind = next((p.get("windSpeedMph") or 0.0 for p in profile if p["pressureMbar"] == 500), 0.0)
    bulk_shear_estimate = abs(mid_wind - sfc_wind)

    return {
        "timestamp": data.get("time", [""])[0],
        "bulkShearMph0to6km": round(bulk_shear_estimate, 1),
        "verticalSounding": profile
    }


def parse_wind_mph(wind_raw: Any) -> float:
    """Extracts mph from NWS strings like '5 mph', '5 to 10 mph', or quantitative dicts."""
    if isinstance(wind_raw, dict):
        val = wind_raw.get("value")
        return round(float(val) * 0.621371, 1) if val is not None else 0.0
    nums = [float(tok) for tok in str(wind_raw).split() if tok.replace(".", "", 1).isdigit()]
    return round(nums[-1], 1) if nums else 0.0


def parse_nws_hourly_periods(periods: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    results = []
    for p in periods[:48]:
        start_time = p.get("startTime", "")
        hour_label = "hr"
        try:
            # Keeps the local timezone offset (e.g., -05:00 EST) intact
            dt = datetime.fromisoformat(start_time)
            hour_label = dt.strftime("%I%p").lstrip("0").lower()
        except Exception:
            pass

        temp_val = float(p.get("temperature", 60))
        temp_f = round((temp_val * 9.0 / 5.0) + 32.0, 1) if p.get("temperatureUnit") == "C" else round(temp_val, 1)

        dew_c = p.get("dewpoint", {}).get("value")
        dew_f = round((dew_c * 9.0 / 5.0) + 32.0, 1) if dew_c is not None else round(temp_f - 10.0, 1)

        rh_val = p.get("relativeHumidity", {}).get("value")
        rh = int(round(rh_val)) if rh_val is not None else 60

        pop_val = p.get("probabilityOfPrecipitation", {}).get("value")
        pop = int(round(pop_val)) if pop_val is not None else 0

        wind_mph = parse_wind_mph(p.get("windSpeed", "0 mph"))
        gust_raw = p.get("windGust")
        gust_mph = parse_wind_mph(gust_raw) if gust_raw else None

        short_fcst = str(p.get("shortForecast", "")).lower()
        has_thunder = "thunder" in short_fcst or "t-storm" in short_fcst

        results.append({
            "hourLabel": hour_label,
            "tempF": temp_f,
            "dewPointF": dew_f,
            "relativeHumidity": rh,
            "popPercent": pop,
            "windSpeedMph": wind_mph,
            "windGustMph": gust_mph,
            "hasThunder": has_thunder
        })

    return results


def deg_to_compass(deg: float) -> str:
    dirs = [
        "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
        "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"
    ]
    idx = int((deg + 11.25) // 22.5) % 16
    return f"{dirs[idx]} ({int(round(deg))}°)"


def calculate_lcl(temp_f: float, dew_point_f: float) -> float:
    temp_c = (temp_f - 32.0) * 5.0 / 9.0
    dew_c = (dew_point_f - 32.0) * 5.0 / 9.0
    spread = temp_c - dew_c
    return max(0.0, spread * 125.0)
