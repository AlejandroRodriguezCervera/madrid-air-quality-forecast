import pandas as pd

from aqf import ingest

HEADER = "PROVINCIA;MUNICIPIO;ESTACION;MAGNITUD;PUNTO_MUESTREO;ANO;MES;DIA;" + ";".join(
    f"H{h:02d};V{h:02d}" for h in range(1, 25)
)


def _row(station, mag, day, values, flag="V"):
    cells = ";".join(f"{v};{flag if i != 5 else 'N'}" for i, v in enumerate(values))
    return f"28;079;{station};{mag};28079{station:03d}_{mag}_8;2024;01;{day:02d};{cells}"


def test_parse_wide_to_long_keeps_only_valid_values():
    csv = "\n".join([HEADER, _row(8, 8, 1, range(24)), _row(8, 1, 1, range(24))])
    long = ingest.parse_wide(ingest.read_wide_csv(csv.encode()))
    # magnitude 1 (SO2) is not modelled; the 6th hour is flagged invalid ('N')
    assert set(long["pollutant"]) == {"NO2"}
    assert len(long) == 23
    assert long["timestamp"].min() == pd.Timestamp("2024-01-01 00:00")
    assert long.set_index("timestamp").loc["2024-01-01 23:00", "value"] == 23


def test_combine_prefers_validated_history():
    t = pd.Timestamp("2024-01-01")
    hist = pd.DataFrame({"station": [8], "pollutant": ["NO2"], "timestamp": [t], "value": [10.0]})
    rt = pd.DataFrame(
        {
            "station": [8, 8],
            "pollutant": ["NO2"] * 2,
            "timestamp": [t, t + pd.Timedelta("1h")],
            "value": [99.0, 12.0],
        }
    )
    out = ingest.combine(hist, rt)
    assert out["value"].tolist() == [10.0, 12.0]
