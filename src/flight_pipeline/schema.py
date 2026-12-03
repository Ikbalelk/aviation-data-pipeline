"""Mapping from the BTS 'Reporting Carrier On-Time Performance' columns to the
pipeline's snake_case schema, with expected types and valid ranges."""

BTS_COLUMNS = {
    "FlightDate": "flight_date",
    "Reporting_Airline": "carrier",
    "Flight_Number_Reporting_Airline": "flight_number",
    "Tail_Number": "tail_number",
    "Origin": "origin",
    "Dest": "dest",
    "CRSDepTime": "crs_dep_time",
    "DepTime": "dep_time",
    "DepDelay": "dep_delay",
    "TaxiOut": "taxi_out",
    "TaxiIn": "taxi_in",
    "CRSArrTime": "crs_arr_time",
    "ArrTime": "arr_time",
    "ArrDelay": "arr_delay",
    "Cancelled": "cancelled",
    "Diverted": "diverted",
    "CRSElapsedTime": "crs_elapsed_time",
    "ActualElapsedTime": "actual_elapsed_time",
    "Distance": "distance",
    "CarrierDelay": "carrier_delay",
    "WeatherDelay": "weather_delay",
    "NASDelay": "nas_delay",
    "SecurityDelay": "security_delay",
    "LateAircraftDelay": "late_aircraft_delay",
}

REQUIRED = [
    "flight_date", "carrier", "flight_number", "origin", "dest", "crs_dep_time",
    "crs_arr_time", "cancelled", "diverted", "distance",
]

NUMERIC = [
    "flight_number", "crs_dep_time", "dep_time", "dep_delay", "taxi_out", "taxi_in",
    "crs_arr_time", "arr_time", "arr_delay", "cancelled", "diverted", "crs_elapsed_time",
    "actual_elapsed_time", "distance", "carrier_delay", "weather_delay", "nas_delay",
    "security_delay", "late_aircraft_delay",
]

# (min, max) plausible values used by the quality checks
RANGES = {
    "crs_dep_time": (0, 2400),
    "crs_arr_time": (0, 2400),
    "distance": (10, 6000),
    "dep_delay": (-120, 3000),
    "arr_delay": (-120, 3000),
    "taxi_out": (0, 300),
    "cancelled": (0, 1),
    "diverted": (0, 1),
}

DELAY_CAUSES = ["carrier_delay", "weather_delay", "nas_delay", "security_delay", "late_aircraft_delay"]

DELAY_THRESHOLD_MIN = 15  # industry standard: a flight is "delayed" if it arrives >= 15 min late
