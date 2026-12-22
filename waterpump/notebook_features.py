"""Raw adapter for the original notebook release. Only the export step fits lookups."""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class NotebookFeatures(TransformerMixin, BaseEstimator):
    def fit(self, raw, cleaned):
        self.columns = cleaned.columns.tolist()
        self.raw = self.columns[:-4]
        self.names = {}
        for c in ("installer", "funder"):
            self.names[c] = dict(zip(self.normalize(raw[c]), cleaned[c]))
        self.stats = {}
        for c, limits in {
            "longitude": (29.783537525, 39.7684059883), "latitude": (-11.1125469179, -1.2692637583),
            "population": (1, 2000), "gps_height": (20, 2142), "construction_year": (1970, 2012),
            "amount_tsh": (0, 5000), "num_private": (0, 5)
        }.items():
            values = self.valid(raw[c])
            agg = "mean" if c in ("longitude", "latitude") else "median"
            district = {}
            if c in ("longitude", "latitude", "population"):
                district = values.groupby([raw.region, raw.district_code]).agg(agg).dropna().to_dict()
            self.stats[c] = (limits, district, values.groupby(raw.region).agg(agg).dropna().to_dict(),
                             values.agg(agg))
        return self

    @staticmethod
    def normalize(s):
        return s.fillna("unknown").astype(str).str.lower().str.strip().str.replace(r"\s+", " ", regex=True)

    @staticmethod
    def valid(s):
        if s.name == "latitude":
            return s.mask(s.abs() < .001)
        if s.name == "gps_height":
            return s.mask(s <= 0)
        return s if s.name in ("num_private", "amount_tsh") else s.mask(s == 0)

    def transform(self, rows):
        x = pd.DataFrame(rows).reindex(columns=self.raw).copy()
        for c in self.raw:
            if c not in self.stats:
                if c in self.names:
                    x[c] = self.normalize(x[c]).map(self.names[c]).fillna("other")
                elif c in ("region_code", "district_code"):
                    x[c] = pd.to_numeric(x[c], errors="coerce").astype("Int64")
                else:
                    x[c] = x[c].astype("string").fillna("unknown")
        for c, (limits, district, region, fallback) in self.stats.items():
            s = self.valid(pd.to_numeric(x[c], errors="coerce").astype(float))
            if c in ("population", "construction_year"):
                x[c + "_missing"] = s.isna().astype(int)
            if district:
                keys = pd.Series(list(zip(x.region, x.district_code)), index=x.index)
                s = s.fillna(keys.map(district.get).astype(float))
            x[c] = s.fillna(x.region.map(region)).fillna(fallback).clip(*limits)
        x["amount_tsh_zero"] = x.amount_tsh.eq(0).astype(int)
        x["pump_age"] = pd.to_datetime(x.date_recorded, errors="coerce", format="%Y-%m-%d").dt.year - x.construction_year
        return x[self.columns]
