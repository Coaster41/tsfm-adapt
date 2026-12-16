"""One DatasetSpec per study dataset: the static half of a ``data/datasets.csv`` row plus its reader.

Decisions (Coen, 12-16, and docs/cc-briefs.md "Datasets"; M6) are encoded here; deviations are listed
in docs/DATA_REPORT.md. H follows §3.2 (M 12, W 8, D/B 30, H and sub-hourly 48, physiological 60, M4 own).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

DOMAINS = ("energy", "transport", "web_cloud", "retail", "health", "nature", "finance", "industrial", "synthetic")


@dataclass(frozen=True)
class DatasetSpec:
    dataset_id: str
    display_name: str
    domain: str
    role: str                      # development | holdout | synthetic_control | exploratory
    raw_source: str                # NAS data/raw/<raw_source>/
    source_config: str             # sub-config inside the raw source
    freq: str                      # pandas alias of the processed series
    H: int
    entity_definition: str
    reader: str                    # function name in sources / physio
    reader_kw: dict = field(default_factory=dict)
    pilot_status: str = "not_seen"
    mase_season: int | None = None  # None -> gluonts get_seasonality(freq)
    model_season: int | None = None  # None -> §6.1 rule from freq
    single_window: bool = False     # M4: own H, one test window


def _s(*a, **k) -> DatasetSpec:
    return DatasetSpec(*a, **k)


DEV, HOLD = "development", "holdout"

SPECS: list[DatasetSpec] = [
    # ---- development (25)
    _s("london_smart_meters", "London Smart Meters", "energy", DEV, "london_smart_meters", "", "30T", 48,
       "household", "read_arrow"),
    _s("electricity_h", "Electricity (hourly)", "energy", DEV, "electricity", "H", "H", 48, "client (meter)",
       "read_arrow", pilot_status="seen"),
    _s("solar_h", "Solar (hourly)", "energy", DEV, "solar", "H", "H", 48, "PV plant", "read_arrow"),
    _s("pedestrian", "Pedestrian Counts", "transport", DEV, "pedestrian", "", "H", 48, "sensor", "read_arrow"),
    _s("loop_seattle_h", "LOOP Seattle (hourly)", "transport", DEV, "loop_seattle", "H", "H", 48, "loop detector",
       "read_arrow"),
    _s("sg_carpark", "SG Carpark", "transport", DEV, "sg_carpark", "SG_Carpark/15T", "15T", 48, "car park",
       "read_arrow"),
    _s("wiki", "Wiki", "web_cloud", DEV, "wiki", "longest rolled copy", "D", 30, "page", "read_wiki"),
    _s("boom", "BOOM", "web_cloud", DEV, "boom", "5T", "5T", 48, "sub-dataset (service)", "read_boom"),
    _s("m5", "M5", "retail", DEV, "m5", "", "D", 30, "item x store (bottom level)", "read_arrow",
       reader_kw={"strip_suffix": "_validation"}),
    _s("hierarchical_sales", "Hierarchical Sales", "retail", DEV, "hierarchical_sales", "D", "D", 30,
       "product (bottom level)", "read_arrow"),
    _s("freshretailnet_50k", "FreshRetailNet-50K", "retail", DEV, "freshretailnet_50k", "hours_sale", "H", 48,
       "store x product (bottom level)", "read_freshretail"),
    _s("mitbih", "MIT-BIH Arrhythmia", "health", DEV, "mitbih", "MLII 60 Hz", "S", 60, "subject", "read_mitbih",
       pilot_status="seen", mase_season=1, model_season=1),
    _s("sleep_edf", "Sleep-EDF", "health", DEV, "sleep_edf", "SC Fpz-Cz 60 Hz", "S", 60, "subject",
       "read_sleep_edf", mase_season=1, model_season=1),
    _s("ilinet", "ILINet", "health", DEV, "ilinet", "states", "W", 8, "state (bottom level)", "read_arrow",
       reader_kw={"item_prefix": "states_", "subdir": ""}),
    _s("jena_h", "Jena Weather (hourly)", "nature", DEV, "jena", "H", "H", 48, "weather station", "read_arrow",
       reader_kw={"entity": "jena"}),
    _s("kdd_cup_2018_h", "KDD Cup 2018 (hourly)", "nature", DEV, "kdd_cup_2018", "H", "H", 48,
       "air-quality station", "read_kdd"),
    _s("imos_coastal_ts", "IMOS Coastal T-S", "nature", DEV, "imos_coastal_ts", "Coastal_T_S/H", "H", 48,
       "mooring", "read_arrow"),
    _s("imos_current_velocity", "IMOS Current Velocity", "nature", DEV, "imos_current_velocity",
       "current_velocity/H", "H", 48, "mooring site (deployments merged)", "read_arrow",
       reader_kw={"entity_from": "imos_site"}),
    _s("m4_daily", "M4 Daily", "finance", DEV, "m4_daily", "", "D", 14, "series", "read_arrow", single_window=True),
    _s("m4_monthly", "M4 Monthly", "finance", DEV, "m4_monthly", "", "M", 18, "series", "read_arrow",
       single_window=True),
    _s("oil_prices", "Oil Prices", "finance", DEV, "oil_prices", "Oil_Price/B", "B", 30, "price series (market)",
       "read_arrow", reader_kw={"entity": "variable"}),
    _s("metropt3", "MetroPT-3", "industrial", DEV, "metropt3", "MetroPT-3/5T", "5T", 48, "compressor", "read_arrow",
       reader_kw={"entity": "metropt3_apu"}),
    _s("tennessee_eastman", "Tennessee Eastman", "industrial", DEV, "tennessee_eastman", "fault-free", "3T", 48,
       "simulation run", "read_tennessee_eastman", mase_season=1, model_season=1),
    _s("ett_h", "ETT (hourly)", "industrial", DEV, "ett", "ett1/H+ett2/H", "H", 48, "transformer (ett1, ett2)",
       "read_ett"),
    _s("smart_manufacturing", "Smart Manufacturing", "industrial", DEV, "smart_manufacturing",
       "Smart_Manufacturing/H", "H", 48, "machine", "read_arrow"),
    # ---- hold-out (6)
    _s("eweld", "EWELD", "energy", HOLD, "eweld", "EWELD_Load/15T", "15T", 48, "enterprise (user)", "read_arrow",
       reader_kw={"entity": "variable"}),
    _s("wind_farms", "Wind Farms", "energy", HOLD, "wind_farms", "", "T", 48, "wind farm", "read_arrow"),
    _s("bitbrains", "Bitbrains (fast storage)", "web_cloud", HOLD, "bitbrains", "bitbrains_fast_storage/5T", "5T",
       48, "VM", "read_arrow"),
    _s("azure_vm_2019", "Azure VM 2019", "web_cloud", HOLD, "azure_vm_2019", "azure2019_{D,I,U}/5T", "5T", 48, "VM",
       "read_azure"),
    _s("ppg_dalia", "PPG-DaLiA", "health", HOLD, "ppg_dalia", "wrist BVP 60 Hz", "S", 60, "subject",
       "read_ppg_dalia", mase_season=1, model_season=1),
    _s("us_treasury", "US Treasury", "finance", HOLD, "us_treasury", "US_Term_Structure/B", "B", 30,
       "term structure (one curve)", "read_arrow", reader_kw={"entity": "us_term_structure"}),
    # ---- synthetic / exploratory
    _s("nar_pos", "nar_pos (positive control)", "synthetic", "synthetic_control", "pilot_synthetic", "nar_pos", "H",
       48, "simulated series", "read_pilot_npz", reader_kw={"key": "nar_pos"}, pilot_status="seen",
       mase_season=24, model_season=24),
    _s("dysts", "dysts", "synthetic", "exploratory", "pilot_synthetic", "dysts", "H", 48,
       "trajectory (system x initial condition)", "read_pilot_npz", reader_kw={"key": "dysts"}, pilot_status="seen",
       mase_season=1, model_season=1),
]

BY_ID = {s.dataset_id: s for s in SPECS}
assert len(BY_ID) == len(SPECS) == 33
assert sum(s.role == DEV for s in SPECS) == 25 and sum(s.role == HOLD for s in SPECS) == 6
assert all(s.domain in DOMAINS for s in SPECS)


def mase_season(spec: DatasetSpec) -> int:
    """§2.1: GluonTS get_seasonality(freq); non-calendar rates use 1 (set explicitly in the spec)."""
    if spec.mase_season is not None:
        return spec.mase_season
    from gluonts.time_feature import get_seasonality

    return int(get_seasonality(spec.freq))


_MODEL_SEASON = {"D": 7, "B": 5, "W": 52, "M": 12, "H": 24}


def model_season(spec: DatasetSpec, median_len: int) -> int:
    """§6.1: D -> 7, W -> 52, H -> 24 (extended: B -> 5, M -> 12, sub-hourly -> steps per day) when the
    median series allows >= 2 periods, else 1."""
    if spec.model_season is not None:
        return spec.model_season
    import pandas as pd

    off = pd.tseries.frequencies.to_offset(spec.freq)
    base = off.name.split("-")[0]
    if base in ("min", "T"):
        m = 1440 // off.n
    elif base in ("h", "H") and off.n == 1:
        m = 24
    else:
        m = _MODEL_SEASON.get(base.rstrip("E").replace("ME", "M"), 1)
    return m if median_len >= 2 * m else 1
