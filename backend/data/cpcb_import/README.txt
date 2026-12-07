CPCB National AQI import folder
================================

Place a station-wise CSV or JSON export downloaded from an official CPCB source in this folder.
The application reads files here on its next regional/complaint refresh.

Accepted CSV columns (aliases are also supported):
  station_name, city, state, latitude, longitude, aqi, observed_at, agency, station_id, source_url

Rules:
- The file must be an export from CPCB's official National AQI / CCR portal.
- Keep the original export unchanged and retain the timestamp and source provenance.
- Only an explicit AQI field is accepted. PM2.5/PM10 concentrations are never converted into AQI here.
- A timestamp older than AERIS_CPCB_MAX_AGE_HOURS is not considered current.
- Latitude/longitude are required for proximity-based complaint priority adjustments.
- Rows without coordinates may be displayed only when the city/state explicitly says Delhi, but are never used for distance or priority scoring.
- Do not put a screenshot or manually guessed AQI in this folder.

Official portal: https://app.cpcbccr.com/AQIIndia
CPCB Central Control Room: https://app.cpcbccr.com/ccr
