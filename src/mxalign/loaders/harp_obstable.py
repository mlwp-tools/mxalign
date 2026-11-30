import numpy as np
import xarray as xr
import sqlite3
import pandas as pd

from .registry import register_loader
from ..properties.properties import Properties, Space, Time, Uncertainty
from .base import BaseLoader

COORDS = {
    "longitude": "lon",
    "latitude":"lat",
    "valid_time": "validdate",
    "code": "SID",
    "altitude": "elev",
}
POSITION = ["code", "latitude", "longitude", "altitude"]


@register_loader
class ObstableLoader(BaseLoader):
    """Station observations from harp obstable sqlite files (table SYNOP).

    One point per station position: every report keeps the position (lat, lon, elev) it was reported with, and a
    station that moved (e.g. over a multi-month file) gets one point per position, all with its `code`. A station that
    never moved gives exactly one point, as before. Optional `start_date` / `end_date` ("YYYY-MM-DD") filter the reports.
    """

    name = "harp-obstable"

    space = Space.POINT
    time = Time.OBSERVATION
    uncertainty = Uncertainty.DETERMINISTIC

    def _load(self):
        files = [self.files] if isinstance(self.files, str) else self.files
        frames, variables = [], None
        for f in files:
            conn = sqlite3.connect(f)
            variables = self.variables if self.variables is not None else [
                v for v in pd.read_sql_query("SELECT * FROM SYNOP LIMIT 0", conn).columns if v not in COORDS.values()
            ]
            if self.variables is None and len(files) == 1:
                print(variables)
            where_clauses = []
            start_date = self.kwargs.get("start_date")
            end_date = self.kwargs.get("end_date")
            if start_date:
                where_clauses.append(f"validdate >= {int(pd.Timestamp(start_date).timestamp())}")
            if end_date:
                where_clauses.append(f"validdate < {int(pd.Timestamp(end_date).timestamp())}")
            where = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
            quoted_variables = ", ".join(f'"{v}"' for v in variables)
            query = f"""
                    SELECT SID as code, lat AS latitude, lon AS longitude, elev AS altitude, validdate as valid_time,
                           {quoted_variables}
                    FROM SYNOP
                    {where}
                """
            frames.append(pd.read_sql(query, conn, parse_dates={"valid_time": {"unit": "s"}}))
            conn.close()
        df = pd.concat(frames, ignore_index=True)

        # one point per station position (sorted by code, so a station that never moved keeps its place)
        positions = df[POSITION].drop_duplicates().sort_values(POSITION, na_position="last", kind="stable")
        positions = positions.reset_index(drop=True)
        positions["point_index"] = np.arange(len(positions))
        moved = positions["code"][positions["code"].duplicated(keep=False)].unique()
        if len(moved):
            print(f"[harp-obstable] {len(moved)} stations reported from more than one position, one point per position: "
                  f"{sorted(int(c) for c in moved)}")
        df = df.merge(positions, on=POSITION, how="left")
        ds = df.set_index(["point_index", "valid_time"])[variables].to_xarray().drop_vars("point_index")
        ds = ds.assign_coords(
            code=("point_index", positions["code"].values),
            longitude=("point_index", positions["longitude"].values),
            latitude=("point_index", positions["latitude"].values),
            altitude=("point_index", positions["altitude"].values),
        )
        if not len(moved):  # one point per station: `code` indexed, as the loader always gave it
            ds = ds.set_xindex("code")
        return ds.transpose("valid_time", "point_index")
