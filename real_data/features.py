"""Quarter-level features of the Intern Health Study cohorts 2021--2024 from the
raw survey, daily mood and wearable-sleep files.

  python features.py --raw "<IHS data folder>" --out data

Writes data/ihs_<year>_features.csv (one row per subject and quarter BL..Q4).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

QUARTERS = ["BL", "Q1", "Q2", "Q3", "Q4"]
BASELINE = ["PHQtot0", "depr0", "EFE0", "Neu0", "age", "sex", "ethnicity", "Surgical_Final"]
SURVEY = {"hours": "hours{}", "error": "error1_{}", "sleepAve": "sleepAve{}", "GAD": "GADtot{}",
          "SLE": "SLE{}", "cannabis": "substance_cannabis{}"}     # quarters 1..4
PREVIOUS_ONLY = ("SLE", "cannabis")        # used only as previous-quarter values
MOOD = {2021: "2021 IHS/mood_daily_2021.csv", 2022: "2022 IHS/mood_daily_2022.csv",
        2023: "2023 IHS/Mood/Mood_2023cohort_dailyAverage.csv", 2024: "2024 IHS/Mood_2024_cohort_dailyAverage.csv"}
SLEEP = {
    2021: {"fitbit": "2021 IHS/DailySleep/fitbitsleep_daily_total_episodes_main_2021cohort_all.csv",
           "healthkit": "2021 IHS/DailySleep/healthkit_daily_sleep_2021.csv"},
    2022: {"fitbit": "2022 IHS/daily sleep/fitbit_sleep_daily_total_episodes_main_2022cohort_all.csv",
           "healthkit": "2022 IHS/daily sleep/healthkit_daily_sleep_2022.csv"},
    2023: {"fitbit": ["2023 IHS/Wearable/fitbit_SleepLogs_BLQ1.csv"],
           "garmin": "2023 IHS/Wearable/garmin_SleepSummary_BLQ1Q2.csv"},
    2024: {"fitbit": [f"2024 IHS/Fitbit/Daily/daily_SleepLogs/fitbit_SleepLogs_2024cohort_Q{q}.csv" for q in range(1, 5)],
           "garmin": "2024 IHS/Garmin/garmin_SleepSummary_2024cohort.csv"},
}
ID_MAP = {2023: "2023 IHS/Survey/IHSdata_2023_07162024.csv", 2024: MOOD[2024]}


def quarter_of(dates, year):
    """BL = Apr--Jun of the cohort year, Q1--Q4 the following four calendar quarters."""
    dt = pd.to_datetime(dates, errors="coerce")
    out = pd.Series(pd.NA, index=dates.index, dtype="object")
    starts = [f"{year}-04-01", f"{year}-07-01", f"{year}-10-01", f"{year + 1}-01-01", f"{year + 1}-04-01"]
    ends = [f"{year}-06-30", f"{year}-09-30", f"{year}-12-31", f"{year + 1}-03-31", f"{year + 1}-06-30"]
    for q, start, end in zip(QUARTERS, starts, ends):
        out.loc[(dt >= pd.Timestamp(start)) & (dt <= pd.Timestamp(end))] = q
    return out


def to_date(series):
    return pd.to_datetime(series, errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()


def quarterly(daily, value, prefix, count_name):
    """Quarter mean and number of days of a daily series, and the previous-quarter mean."""
    q = daily.groupby(["userid", "quarter"])[value].agg(**{f"{prefix}_current_mean": "mean",
                                                            f"{prefix}_current_{count_name}": "count"}).reset_index()
    grid = pd.MultiIndex.from_product([pd.Index(q.userid.dropna().unique()), QUARTERS],
                                      names=["userid", "quarter"]).to_frame(index=False).merge(q, how="left")
    grid["k"] = grid.quarter.map({x: i for i, x in enumerate(QUARTERS)})
    grid = grid.sort_values(["userid", "k"]).reset_index(drop=True)
    grid[f"{prefix}_prev_mean"] = grid.groupby("userid")[f"{prefix}_current_mean"].shift(1)
    return grid.drop(columns="k")


def mood(raw, year):
    d = pd.read_csv(raw / MOOD[year], low_memory=False).rename(columns={
        "UserID": "userid", "mood": "value", "STUDY_PARTICIPANT_ID": "userid", "mood_average": "value"})
    d["userid"] = pd.to_numeric(d.userid, errors="coerce")
    d = d[d.userid.notna()].astype({"userid": int})
    d["value"] = pd.to_numeric(d.value, errors="coerce")
    d["quarter"] = quarter_of(pd.to_datetime(d.date, errors="coerce"), year)
    return quarterly(d[d.quarter.notna()], "value", "mood", "n_days")


def sleep(raw, year):
    """Daily minutes asleep (main sleep; averaged over devices), by quarter."""
    days = []
    if year in (2021, 2022):
        for device, minutes in (("fitbit", "minutesasleep.main" if year == 2021 else "asleep.main"),
                                ("healthkit", "asleep")):
            d = pd.read_csv(raw / SLEEP[year][device], low_memory=False).rename(columns={"UserID": "userid"})
            d["userid"] = pd.to_numeric(d.userid, errors="coerce")
            d["sleep_date"] = to_date(d["sleep_date"] if "sleep_date" in d else d["date"])
            d["minutes"] = pd.to_numeric(d[minutes], errors="coerce")
            days.append(d[["userid", "sleep_date", "minutes"]])
    else:
        ids = pd.read_csv(raw / ID_MAP[year], low_memory=False, encoding="latin1" if year == 2023 else None,
                          usecols=["UserID" if year == 2023 else "STUDY_PARTICIPANT_ID", "PARTICIPANTIDENTIFIER"])
        ids = ids.rename(columns={"UserID": "userid", "STUDY_PARTICIPANT_ID": "userid"})
        ids["userid"] = pd.to_numeric(ids.userid, errors="coerce")
        ids = ids.dropna().drop_duplicates().astype({"userid": int})
        for path in SLEEP[year]["fitbit"]:
            d = pd.read_csv(raw / path, low_memory=False).merge(ids, on="PARTICIPANTIDENTIFIER", how="left")
            d = d[d.userid.notna()]
            if "ISMAINSLEEP" in d:
                d = d[d.ISMAINSLEEP.astype(str).str.lower().eq("true")]
            d = d.copy()
            d["sleep_date"] = to_date(d.STARTDATE)
            d["minutes"] = pd.to_numeric(d.MINUTESASLEEP, errors="coerce")
            days.append(d.groupby(["userid", "sleep_date"]).minutes.max().reset_index())
        d = pd.read_csv(raw / SLEEP[year]["garmin"], low_memory=False).merge(ids, on="PARTICIPANTIDENTIFIER", how="left")
        d = d[d.userid.notna()].copy()
        d["sleep_date"] = to_date(d.CALENDARDATE)
        d["minutes"] = pd.to_numeric(d.DURATIONINSECONDS, errors="coerce") / 60.0
        days.append(d.groupby(["userid", "sleep_date"]).minutes.max().reset_index())
    daily = pd.concat(days, ignore_index=True).groupby(["userid", "sleep_date"]).minutes.mean().reset_index()
    daily["quarter"] = quarter_of(daily.sleep_date, year)
    return quarterly(daily[daily.quarter.notna()], "minutes", "sensor_sleep", "n_nights")


def cohort_features(raw, survey_file, year):
    items = [c.format(q) for c in SURVEY.values() for q in range(1, 5)]
    survey = pd.read_csv(raw / survey_file, low_memory=False,
                         usecols=["year", "userid", *BASELINE, *[f"PHQtot{q}" for q in range(1, 5)], *items])
    survey = survey[survey.year.eq(year)].copy()
    depr = pd.to_numeric(survey.depr0, errors="coerce")
    survey["depr0"] = depr.map({1: "Yes", 2: "No"}).where(depr.notna(), pd.NA)
    eth = pd.to_numeric(survey.ethnicity, errors="coerce")
    # Inputs of the prediction model only. The prediction model uses four ethnicity
    # categories; the analysis model (analysis.py) uses three (white, asian, other),
    # as in the paper. The two codings need not agree, because the predictions
    # enter VA-PPI as fixed inputs of a model trained elsewhere.
    survey["ethnicity"] = eth.map({1: "white", 4: "asian", 8: "multiracial"}).fillna("other_minoritized").where(eth.notna(), pd.NA)
    rows = []
    for q, quarter in enumerate(QUARTERS):
        row = survey[["userid", "year", *BASELINE]].copy()
        if q == 0:
            row["PHQtot0"] = np.nan                     # the BL outcome is the target, not an input
        row["quarter"], row["post_intern_time"] = quarter, q
        row["target_phq"] = pd.to_numeric(survey[f"PHQtot{q}"], errors="coerce")
        row["phq_prev"] = pd.to_numeric(survey[f"PHQtot{q - 1}"], errors="coerce") if q else np.nan
        row["phq_prev_observed"] = row.phq_prev.notna().astype(int)
        for name, column in SURVEY.items():          # previous-quarter value (and current, where used)
            if name not in PREVIOUS_ONLY:
                row[f"{name}_current"] = pd.to_numeric(survey[column.format(q)], errors="coerce") if q else np.nan
            row[f"{name}_prev"] = pd.to_numeric(survey[column.format(q - 1)], errors="coerce") if q > 1 else np.nan
        rows.append(row)
    long = pd.concat(rows, ignore_index=True)
    long = long.merge(mood(raw, year), on=["userid", "quarter"], how="left")
    long = long.merge(sleep(raw, year), on=["userid", "quarter"], how="left")
    return long.sort_values(["userid", "post_intern_time"]).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", required=True, help="folder with the raw IHS files")
    parser.add_argument("--survey", default="IHSdata_survey2021to2024_05192026.csv")
    parser.add_argument("--out", default="data")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for year in (2021, 2022, 2023, 2024):
        cohort_features(Path(args.raw), args.survey, year).to_csv(out / f"ihs_{year}_features.csv", index=False)


if __name__ == "__main__":
    main()
