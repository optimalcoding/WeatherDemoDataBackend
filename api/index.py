import asyncio
from datetime import datetime
from typing import Any, Dict, List
from urllib.parse import quote, quote_plus
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
import httpx

app = FastAPI(
    title="Atmosphere Weather Backend",
    description="Dual-API weather proxy: NOAA/NWS Forecast & Direct Alerts + RainViewer Radar API",
    version="1.6.0"
)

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
        "providers": ["NOAA NWS API", "RainViewer Weather Maps API"],
        "endpoints": ["/api/weather", "/docs"]
    }


@app.get("/api/weather")
async def get_weather(
    lat: float = Query(..., description="Latitude coordinate", ge=-90, le=90),
    lon: float = Query(..., description="Longitude coordinate", ge=-180, le=180)
):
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

        # Extract NWS Zone & County UGC codes for direct showsigwx.php bulletin links
        warn_zone = (props.get("forecastZone") or "").rstrip("/").split("/")[-1]
        warn_county = (props.get("county") or "").rstrip("/").split("/")[-1]
        fire_zone = (props.get("fireWeatherZone") or "").rstrip("/").split("/")[-1] or warn_zone

        rel_loc = props.get("relativeLocation", {}).get("properties", {})
        city = rel_loc.get("city", "Unknown")
        state = rel_loc.get("state", "")
        location_display = f"{city}, {state}" if state else city

        hourly_url = props.get("forecastHourly") or f"https://api.weather.gov/gridpoints/{wfo}/{grid_x},{grid_y}/forecast/hourly"
        stations_url = props.get("observationStations") or f"https://api.weather.gov/gridpoints/{wfo}/{grid_x},{grid_y}/stations"
        alerts_url = f"https://api.weather.gov/alerts/active?point={lat},{lon}"
        rainviewer_url = "https://api.rainviewer.com/public/weather-maps.json"

        hourly_res, stations_res, alerts_res, radar_res = await asyncio.gather(
            client.get(hourly_url, headers=NWS_HEADERS),
            client.get(stations_url, headers=NWS_HEADERS),
            client.get(alerts_url, headers=NWS_HEADERS),
            client.get(rainviewer_url),
            return_exceptions=True
        )

        if isinstance(hourly_res, Exception) or hourly_res.status_code != 200:
            raise HTTPException(status_code=502, detail="Failed to fetch NWS hourly forecast.")

        hourly_periods = hourly_res.json().get("properties", {}).get("periods", [])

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
                            if candidate.get("windSpeed", {}).get("value") is not None:
                                obs_props = candidate
                                break

        # Build Direct NWS Advisory Bulletin URL (showsigwx.php)
        active_alert = None
        active_alert_url = None
        if not isinstance(alerts_res, Exception) and alerts_res.status_code == 200:
            features = alerts_res.json().get("features", [])
            if features:
                alert_props = features[0].get("properties", {})
                active_alert = alert_props.get("event")
                ugcs = alert_props.get("geocode", {}).get("UGC", [])
                z_code = warn_zone or next((u for u in ugcs if "Z" in u), "")
                c_code = warn_county or next((u for u in ugcs if "C" in u), "")
                place_enc = quote(f"{city} {state}".strip())
                prod_enc = quote_plus(active_alert or "")
                active_alert_url = (
                    f"https://forecast.weather.gov/showsigwx.php?"
                    f"warnzone={z_code}&warncounty={c_code}&firewxzone={fire_zone}"
                    f"&local_place1={place_enc}&product1={prod_enc}&lat={lat}&lon={lon}"
                )

        # RainViewer API: last 4 radar frames
        rainviewer_host = "https://tilecache.rainviewer.com"
        rainviewer_frames: List[str] = []
        if not isinstance(radar_res, Exception) and radar_res.status_code == 200:
            rv_json = radar_res.json()
            rainviewer_host = rv_json.get("host", rainviewer_host)
            past_frames = rv_json.get("radar", {}).get("past", [])
            rainviewer_frames = [f.get("path") for f in past_frames[-4:] if f.get("path")]

        meteogram_points = parse_nws_hourly_periods(hourly_periods)
        fallback = meteogram_points[0] if meteogram_points else None

        obs_temp_c = obs_props.get("temperature", {}).get("value") if obs_props else None
        obs_dew_c = obs_props.get("dewpoint", {}).get("value") if obs_props else None
        obs_rh = obs_props.get("relativeHumidity", {}).get("value") if obs_props else None
        obs_wind_obj = obs_props.get("windSpeed", {}) if obs_props else {}
        obs_wind_val = obs_wind_obj.get("value")
        obs_text = (obs_props.get("textDescription") or "").strip() if obs_props else ""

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
            current_wind = fallback["windSpeedMph"] if fallback else 0.0

        obs_wind_dir = obs_props.get("windDirection", {}).get("value") if obs_props else None
        fallback_dir = hourly_periods[0].get("windDirection", "VRB") if hourly_periods else "VRB"

        if current_wind == 0.0:
            current_wind_dir = "Calm"
        elif obs_wind_val is not None and obs_wind_dir is not None:
            current_wind_dir = deg_to_compass(float(obs_wind_dir))
        else:
            current_wind_dir = fallback_dir

        current_pop = fallback["popPercent"] if fallback else 0
        current_condition = obs_text if obs_text else (
            hourly_periods[0].get("shortForecast", "Partly Cloudy") if hourly_periods else "Partly Cloudy"
        )
        is_daytime = bool(hourly_periods[0].get("isDaytime", True)) if hourly_periods else True

        return {
            "locationName": location_display,
            "latitude": lat,
            "longitude": lon,
            "cwa": wfo,
            "gridX": grid_x,
            "gridY": grid_y,
            "rainViewerHost": rainviewer_host,
            "rainViewerFrames": rainviewer_frames,
            "latestRadarPath": rainviewer_frames[-1] if rainviewer_frames else None,
            "current": {
                "temperatureF": current_temp,
                "dewPointF": current_dew,
                "relativeHumidity": current_rh,
                "windSpeedMph": current_wind,
                "windDirection": current_wind_dir,
                "precipChancePercent": current_pop,
                "condition": current_condition,
                "isDaytime": is_daytime,
                "cloudBaseMeters": round(calculate_lcl(current_temp, current_dew), 1)
            },
            "activeAlertHeadline": active_alert,
            "activeAlertUrl": active_alert_url,
            "hourlyMeteogram": meteogram_points
        }


def parse_wind_mph(wind_raw: Any) -> float:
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

        short_fcst_raw = str(p.get("shortForecast", "Cloudy"))
        short_fcst = short_fcst_raw.lower()
        has_thunder = "thunder" in short_fcst or "t-storm" in short_fcst
        is_day = bool(p.get("isDaytime", True))

        results.append({
            "hourLabel": hour_label,
            "tempF": temp_f,
            "dewPointF": dew_f,
            "relativeHumidity": rh,
            "popPercent": pop,
            "windSpeedMph": wind_mph,
            "windGustMph": gust_mph,
            "hasThunder": has_thunder,
            "shortForecast": short_fcst_raw,
            "isDaytime": is_day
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
    return max(0.0, (temp_c - dew_c) * 125.0)
