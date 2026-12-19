import numpy as np
import pandas as pd

from aqf import features as F


def test_shape_and_columns(synthetic):
    meas, w = synthetic
    ds = F.build_dataset(meas, w)
    assert set(F.FEATURES) <= set(ds.columns)
    assert ds.groupby(["issue_date", "station"]).size().eq(24).all()
    assert ds["horizon"].between(1, 24).all()


def test_no_leakage(synthetic):
    """Every lag feature must be computable from data at or before 23:00 of the issue day."""
    meas, w = synthetic
    ds = F.build_dataset(meas, w)
    no2 = meas[meas.pollutant == "NO2"].set_index(["station", "timestamp"])["value"]
    row = ds.sample(1, random_state=3).iloc[0]
    issue_end = row.issue_date + pd.Timedelta(hours=23)
    assert row.target_time > issue_end
    assert row.target == no2[(row.station, row.target_time)]
    assert row.last_obs == no2[(row.station, issue_end)]
    assert row.same_hour_today == no2[(row.station, row.target_time - pd.Timedelta(days=1))]
    assert row.same_hour_last_week == no2[(row.station, row.target_time - pd.Timedelta(days=7))]


def test_serving_matches_training(synthetic):
    """The single-day production batch must equal the same rows of the training table."""
    meas, w = synthetic
    full = F.build_dataset(meas, w)
    day = full["issue_date"].iloc[len(full) // 2]
    one = F.build_dataset(meas, w, issue_days=pd.DatetimeIndex([day]), with_target=False)
    ref = full[full.issue_date == day].reset_index(drop=True)
    np.testing.assert_allclose(one[F.FEATURES].to_numpy(float), ref[F.FEATURES].to_numpy(float))
