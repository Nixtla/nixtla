from datetime import datetime, timezone

import pandas as pd

import pytest

from nixtla import NixtlaClient


@pytest.fixture
def client():
    """`audit_data` and `clean_data` never reach the API, so this needs no
    credentials -- unlike the shared `custom_client` fixture these tests used to
    take, which also deletes fine-tuned models on teardown."""
    return NixtlaClient(api_key="dummy", base_url="http://localhost")


@pytest.fixture(params=["pandas", "polars"])
def backend(request):
    if request.param == "pandas":
        return pd.DataFrame
    return pytest.importorskip("polars").from_pandas


@pytest.fixture
def audit_kwargs(common_kwargs, backend):
    return {**common_kwargs, "freq": "D" if backend is pd.DataFrame else "1d"}


def test_audit_data_all_pass(
    client, backend, df_ok, audit_kwargs
):
    df = backend(df_ok)
    all_pass, fail_dfs, case_specific_dfs = client.audit_data(
        df=df, **audit_kwargs
    )
    assert all_pass
    assert len(fail_dfs) == 0
    assert len(case_specific_dfs) == 0


def test_audit_data_with_duplicates(
    client, backend, df_with_duplicates_set2, audit_kwargs
):
    df = backend(df_with_duplicates_set2)
    all_pass, fail_dfs, case_specific_dfs = client.audit_data(
        df=df, **audit_kwargs
    )
    assert not all_pass
    assert len(case_specific_dfs) == 0
    assert len(fail_dfs) == 2
    assert "D001" in fail_dfs
    # The two duplicate rows should be returned
    assert len(fail_dfs["D001"]) == 2
    assert "D002" in fail_dfs
    ## D002 can not be run with duplicates
    assert fail_dfs["D002"] is None


def test_clean_data_with_duplicates(
    client, backend, df_with_duplicates_set2, audit_kwargs
):
    df = backend(df_with_duplicates_set2)
    all_pass, fail_dfs, case_specific_dfs = client.audit_data(
        df=df, **audit_kwargs
    )
    cleaned_df, all_pass, fail_dfs, case_specific_dfs = client.clean_data(
        df=df,
        fail_dict=fail_dfs,
        case_specific_dict=case_specific_dfs,
        agg_dict={"y": "sum"},
        **audit_kwargs
    )
    assert all_pass
    assert len(fail_dfs) == 0
    assert len(case_specific_dfs) == 0
    assert len(cleaned_df) == 3


def test_clean_data_raises_valueerror(
    client, backend, df_with_duplicates_set2, audit_kwargs
):
    df = backend(df_with_duplicates_set2)
    _, fail_dfs, case_specific_dfs = client.audit_data(
        df=df, **audit_kwargs
    )
    with pytest.raises(
        ValueError, match="agg_dict must be provided to resolve D001 failure."
    ):
        client.clean_data(
            df=df,
            fail_dict=fail_dfs,
            case_specific_dict=case_specific_dfs,
            **audit_kwargs
        )


def test_audit_data_with_missing_dates(
    client, backend, df_with_missing_dates, audit_kwargs
):
    df = backend(df_with_missing_dates)
    all_pass, fail_dfs, case_specific_dfs = client.audit_data(
        df=df, **audit_kwargs
    )
    assert not all_pass
    assert len(case_specific_dfs) == 0
    assert len(fail_dfs) == 1
    assert "D002" in fail_dfs
    assert len(fail_dfs["D002"]) == 2  # Two missing dates should be returned


def test_clean_data_with_missing_dates(
    client, backend, df_with_missing_dates, audit_kwargs
):
    df = backend(df_with_missing_dates)
    # First audit to get fail_dfs and case_specific_dfs
    _, fail_dfs, case_specific_dfs = client.audit_data(
        df=df, **audit_kwargs
    )
    cleaned_df, all_pass, fail_dfs, case_specific_dfs = client.clean_data(
        df=df,
        fail_dict=fail_dfs,
        case_specific_dict=case_specific_dfs,
        agg_dict={"y": "sum"},
        **audit_kwargs
    )
    assert all_pass
    assert len(fail_dfs) == 0
    assert len(case_specific_dfs) == 0
    assert len(cleaned_df) == 6  # Two missing rows added.
    assert pd.to_datetime("2023-01-02") in pd.to_datetime(cleaned_df["ds"]).values


def test_audit_data_with_duplicates_and_missing_dates(
    client, backend, df_with_duplicates_and_missing_dates, audit_kwargs
):
    df = backend(df_with_duplicates_and_missing_dates)
    all_pass, fail_dfs, case_specific_dfs = client.audit_data(
        df=df, **audit_kwargs
    )
    assert not all_pass
    assert len(case_specific_dfs) == 0
    assert len(fail_dfs) == 2
    assert "D001" in fail_dfs
    assert len(fail_dfs["D001"]) == 2  # The two duplicate rows should be returned
    assert "D002" in fail_dfs
    assert fail_dfs["D002"] is None  # D002 can not be run with duplicates


def test_clean_data_with_duplicates_and_missing_dates(
    client, backend, df_with_duplicates_and_missing_dates, audit_kwargs
):
    df = backend(df_with_duplicates_and_missing_dates)
    # First audit to get fail_dfs and case_specific_dfs
    _, fail_dfs, case_specific_dfs = client.audit_data(
        df=df, **audit_kwargs
    )

    # Clean Data (pass 1 will clear the duplicates)
    cleaned_df, all_pass, fail_dfs, case_specific_dfs = client.clean_data(
        df=df,
        fail_dict=fail_dfs,
        case_specific_dict=case_specific_dfs,
        agg_dict={"y": "sum"},
        **audit_kwargs
    )
    assert not all_pass
    assert len(fail_dfs) == 1
    # Since duplicates have been removed, D002 has been run now.
    assert "D002" in fail_dfs
    assert len(fail_dfs["D002"]) == 1
    assert len(case_specific_dfs) == 0
    assert len(cleaned_df) == 4  # Two duplicates rows consolidated into one.

    # Clean Data (pass 2 will clear the missing dates)
    cleaned_df, all_pass, fail_dfs, case_specific_dfs = client.clean_data(
        df=cleaned_df,
        fail_dict=fail_dfs,
        case_specific_dict=case_specific_dfs,
        **audit_kwargs
    )
    assert all_pass
    assert len(fail_dfs) == 0
    assert len(case_specific_dfs) == 0
    # Two duplicates rows consolidated into one plus one missing row added.
    assert len(cleaned_df) == 5


def test_audit_data_with_cat_columns(
    client, backend, df_with_cat_columns, audit_kwargs
):
    df = backend(df_with_cat_columns)
    all_pass, fail_dfs, case_specific_dfs = client.audit_data(
        df=df, **audit_kwargs
    )
    assert not all_pass
    assert len(case_specific_dfs) == 0
    assert len(fail_dfs) == 1
    assert "F001" in fail_dfs
    assert fail_dfs["F001"].shape[1] == 2  # Should return both categorical columns


def test_audit_data_with_negative_vals(
    client, backend, df_negative_vals, audit_kwargs
):
    df = backend(df_negative_vals)
    all_pass, fail_dfs, case_specific_dfs = client.audit_data(
        df=df, **audit_kwargs
    )
    assert not all_pass
    assert len(fail_dfs) == 0
    assert len(case_specific_dfs) == 1
    assert "V001" in case_specific_dfs
    assert case_specific_dfs["V001"].shape[0] == 3  # should return all negative values


def test_clean_data_with_negative_vals_without_cleaning_case_specific(
    client, backend, df_negative_vals, audit_kwargs
):
    df = backend(df_negative_vals)
    _, fail_dfs, case_specific_dfs = client.audit_data(
        df=df, **audit_kwargs
    )
    _, all_pass, fail_dfs, case_specific_dfs = client.clean_data(
        df=df,
        fail_dict=fail_dfs,
        case_specific_dict=case_specific_dfs,
        # clean_case_specific=False, # Default
        **audit_kwargs
    )
    assert not all_pass
    assert len(fail_dfs) == 0
    assert len(case_specific_dfs) == 1
    assert "V001" in case_specific_dfs
    assert case_specific_dfs["V001"].shape[0] == 3  # should return all negative values


def test_clean_data_with_negative_vals_cleaning_case_specific(
    client, backend, df_negative_vals, audit_kwargs
):
    df = backend(df_negative_vals)
    _, fail_dfs, case_specific_dfs = client.audit_data(
        df=df, **audit_kwargs
    )
    cleaned_df, all_pass, fail_dfs, case_specific_dfs = client.clean_data(
        df=df,
        fail_dict=fail_dfs,
        case_specific_dict=case_specific_dfs,
        clean_case_specific=True,
        **audit_kwargs
    )
    assert not all_pass
    assert len(fail_dfs) == 0
    assert len(case_specific_dfs) == 1
    assert "V002" in case_specific_dfs
    assert case_specific_dfs["V002"].shape[0] == 1  # should return leading zeros

    # test second pass
    # Clean Data, second pass (removes leading zeros)
    cleaned_df, all_pass, fail_dfs, case_specific_dfs = client.clean_data(
        df=cleaned_df,
        fail_dict=fail_dfs,
        case_specific_dict=case_specific_dfs,
        clean_case_specific=True,
        **audit_kwargs
    )

    assert all_pass
    assert len(fail_dfs) == 0
    assert len(case_specific_dfs) == 0


def test_audit_data_leading_zeros(
    client, backend, df_leading_zeros_set2, audit_kwargs
):
    df = backend(df_leading_zeros_set2)
    all_pass, fail_dfs, case_specific_dfs = client.audit_data(
        df=df, **audit_kwargs
    )
    assert not all_pass
    assert len(fail_dfs) == 0
    assert len(case_specific_dfs) == 1
    assert "V002" in case_specific_dfs
    assert (
        case_specific_dfs["V002"].shape[0] == 2
    )  # should return ids with leading zeros


def test_clean_data_leading_zeroes_without_cleaning_case_specific(
    client, backend, df_leading_zeros_set2, audit_kwargs
):
    df = backend(df_leading_zeros_set2)
    _, fail_dfs, case_specific_dfs = client.audit_data(
        df=df, **audit_kwargs
    )
    _, all_pass, fail_dfs, case_specific_dfs = client.clean_data(
        df=df,
        fail_dict=fail_dfs,
        case_specific_dict=case_specific_dfs,
        # clean_case_specific=False,  # Default
        **audit_kwargs
    )
    assert not all_pass
    assert len(fail_dfs) == 0
    assert len(case_specific_dfs) == 1
    assert "V002" in case_specific_dfs
    assert (
        case_specific_dfs["V002"].shape[0] == 2
    )  # should return ids with leading zeros


def test_clean_data_with_cleaning_case_specific(
    client, backend, df_leading_zeros_set2, audit_kwargs
):
    df = backend(df_leading_zeros_set2)
    _, fail_dfs, case_specific_dfs = client.audit_data(
        df=df, **audit_kwargs
    )
    cleaned_df, all_pass, fail_dfs, case_specific_dfs = client.clean_data(
        df=df,
        fail_dict=fail_dfs,
        case_specific_dict=case_specific_dfs,
        clean_case_specific=True,
        **audit_kwargs
    )
    assert all_pass
    assert len(fail_dfs) == 0
    assert len(case_specific_dfs) == 0
    assert len(cleaned_df) == 7  # all leading zeros removed, zero series unchanged


def test_polars_duplicate_and_gap_repairs(client):
    pl = pytest.importorskip("polars")
    df = pl.DataFrame(
        {
            "series": ["a"] * 3,
            "day": pl.Series([1, 1, 3], dtype=pl.Int32),
            "sales": [2, 4, 6],
            "extra": [2, 5, 7],
        }
    )
    args = dict(freq=1, id_col="series", time_col="day", target_col="sales")
    passed, fail, cases = client.audit_data(df, **args)
    assert not passed and not cases
    assert fail["D001"].equals(df.head(2))
    assert fail["D002"] is None

    with pytest.raises(ValueError, match="Missing aggregation rules"):
        client.clean_data(df, fail, cases, agg_dict={"sales": "sum"}, **args)
    grouped, passed, fail, cases = client.clean_data(
        df,
        fail,
        cases,
        agg_dict={"sales": "sum", "extra": lambda s: s.max() - s.min()},
        **args,
    )
    assert not passed and not cases
    assert grouped.sort("day").rows() == [("a", 1, 6, 3), ("a", 3, 6, 0)]
    assert list(fail) == ["D002"]
    assert fail["D002"].rows() == [("a", 2)]
    filled, passed, fail, cases = client.clean_data(grouped, fail, cases, **args)
    assert passed and not fail and not cases
    assert filled.schema == df.schema
    assert filled.sort("day").rows() == [
        ("a", 1, 6, 3),
        ("a", 2, None, None),
        ("a", 3, 6, 0),
    ]


def test_polars_value_repairs_use_time_order(client):
    pl = pytest.importorskip("polars")
    df = pl.DataFrame(
        {
            "unique_id": ["a", "b", "a", "b", "a", "b"],
            "ds": [3, 2, 1, 3, 2, 1],
            "y": [-2, 0, 0, 0, 4, 0],
        }
    )
    passed, fail, cases = client.audit_data(df, freq=1)
    assert not passed and not fail
    assert cases["V001"].equals(df.head(1))
    assert cases["V002"].columns == [
        "unique_id", "first_index", "first_nonzero_index", "first_nonzero_ds"
    ]
    assert cases["V002"].rows() == [("a", 2, 4, 2)]
    unchanged, passed, _, _ = client.clean_data(df, fail, cases, freq=1)
    assert unchanged.equals(df) and not passed
    cleaned, passed, fail, cases = client.clean_data(
        df, fail, cases, freq=1, clean_case_specific=True
    )
    assert passed and not fail and not cases
    assert cleaned.sort("unique_id", "ds").rows() == [
        ("a", 2, 4),
        ("a", 3, 0),
        ("b", 1, 0),
        ("b", 2, 0),
        ("b", 3, 0),
    ]


@pytest.mark.parametrize("time_type", ["string", "date"])
def test_polars_categorical_and_date_reports(client, time_type):
    pl = pytest.importorskip("polars")
    df = pl.DataFrame(
        {
            "unique_id": ["a", "a"],
            "ds": ["2024-01-01", "2024-01-03"],
            "y": [2, 3],
            "city": ["A", "B"],
            "kind": ["x", "y"],
        }
    ).with_columns(pl.col("kind").cast(pl.Categorical))
    if time_type == "date":
        df = df.with_columns(pl.col("ds").str.to_date())
    passed, fail, cases = client.audit_data(df, freq="1d", end="2024-01-04")
    assert not passed and not cases
    assert fail["F001"].equals(df.select("city", "kind"))
    assert fail["D002"]["ds"].dt.strftime("%Y-%m-%d").to_list() == [
        "2024-01-02",
        "2024-01-04",
    ]


def test_pandas_audit_preserves_index_labels(client):
    df = pd.DataFrame(
        {"unique_id": ["a"] * 3, "ds": [2, 1, 3], "y": [4, 0, -1]},
        index=[13, 25, 7],
    )
    _, _, cases = client.audit_data(df, freq=1)
    pd.testing.assert_frame_equal(cases["V001"], df.iloc[[2]])
    assert cases["V002"].to_dict("records") == [
        {
            "unique_id": "a",
            "first_index": 25,
            "first_nonzero_index": 13,
            "first_nonzero_ds": 2,
        }
    ]


def test_pandas_missing_dates_preserve_index_labels(client):
    df = pd.DataFrame(
        {"unique_id": ["a", "a"], "ds": [1, 3], "y": [4, 6]}, index=[23, 17]
    )
    _, fail, cases = client.audit_data(df, freq=1)
    expected = pd.DataFrame({"unique_id": ["a"], "ds": [2]}, index=[1])
    pd.testing.assert_frame_equal(fail["D002"], expected)
    cleaned, passed, _, _ = client.clean_data(df, fail, cases, freq=1)
    assert passed
    pd.testing.assert_frame_equal(cleaned, pd.concat([df, expected]))


def test_polars_duplicate_and_leading_zero_repair_together(client):
    pl = pytest.importorskip("polars")
    df = pl.DataFrame(
        {
            "unique_id": ["a", "b", "b", "a", "b", "a"],
            "ds": [3, 1, 1, 1, 2, 2],
            "y": [9, 2, 2, 0, 3, 5],
        }
    )
    _, fail, cases = client.audit_data(df, freq=1, end="per_serie")
    cleaned, _, _, cases = client.clean_data(
        df, fail, cases, freq=1, clean_case_specific=True, agg_dict={"y": "mean"}
    )
    assert not cases
    assert cleaned.sort("unique_id", "ds").rows() == [
        ("a", 2, 5),
        ("a", 3, 9),
        ("b", 1, 2),
        ("b", 2, 3),
    ]


def test_polars_aggregation_skips_missing_values(client):
    pl = pytest.importorskip("polars")
    values = [None, float("nan"), 3.0, 3.0, 5.0, float("nan"), None, None]
    rules = {
        "y": "first",
        "end": "last",
        "distinct": "nunique",
        "valid": "count",
        "rows": "size",
        "total": "sum",
    }
    df = pl.DataFrame(
        {
            "unique_id": ["a"] * 8,
            "ds": [1] * 7 + [2],
            **{col: values for col in rules},
        }
    )
    _, fail, cases = client.audit_data(df, freq=1)
    cleaned, passed, fail, cases = client.clean_data(
        df, fail, cases, freq=1, agg_dict=rules
    )
    assert passed and not fail and not cases
    assert cleaned.sort("ds").select(list(rules)).rows() == [
        (3, 5, 2, 3, 7, 11),
        (None, None, 0, 0, 1, 0),
    ]


def test_polars_unknown_aggregation(client):
    pl = pytest.importorskip("polars")
    df = pl.DataFrame({"unique_id": ["a", "a"], "ds": [1, 1], "y": [1, 2]})
    _, fail, cases = client.audit_data(df, freq=1)
    with pytest.raises(
        ValueError, match="Unsupported aggregation 'abs' for column 'y'"
    ):
        client.clean_data(df, fail, cases, freq=1, agg_dict={"y": "abs"})


def test_clean_reaudits_custom_target(client, backend):
    df = backend(
        pd.DataFrame({"unique_id": ["a", "a"], "ds": [1, 1], "sales": [-1, -2]})
    )
    args = dict(freq=1, target_col="sales")
    _, fail, cases = client.audit_data(df, **args)
    cleaned, passed, fail, cases = client.clean_data(
        df, fail, cases, agg_dict={"sales": "sum"}, **args
    )
    assert not passed and not fail
    assert list(cleaned["sales"]) == [-3]
    assert cases["V001"].equals(cleaned)


def test_timezone_aware_dates_with_iso_bounds(client, backend, audit_kwargs):
    dates = pd.date_range("2024-01-01", periods=5, tz="UTC")
    df = backend(
        pd.DataFrame({"unique_id": ["a"] * 3, "ds": dates[[0, 1, 3]], "y": [1, 2, 3]})
    )
    passed, failures, cases = client.audit_data(
        df, start="2024-01-01", end="2024-01-05", **audit_kwargs
    )
    assert not passed and not cases
    assert list(failures) == ["D002"]
    missing = failures["D002"]
    if isinstance(missing, pd.DataFrame):
        missing = missing.reset_index(drop=True)
    expected = pd.DataFrame({"unique_id": ["a", "a"], "ds": dates[[2, 4]]})
    assert missing.equals(backend(expected))


def test_polars_zoned_bounds_on_naive_dates(client):
    pl = pytest.importorskip("polars")
    df = pl.DataFrame({"unique_id": ["a"], "ds": [datetime(2024, 1, 1)], "y": [1]})
    _, failures, _ = client.audit_data(
        df, freq="1h", start="2024-01-01T01:00:00+02:00",
        end=datetime(2024, 1, 1, 1, tzinfo=timezone.utc),
    )
    assert failures["D002"]["ds"].to_list() == [
        datetime(2023, 12, 31, 23), datetime(2024, 1, 1, 1)
    ]


@pytest.mark.parametrize("start", ["2023-12-31T23:00", "2024-01-01T01:00:00+02:00"])
def test_daily_grid_with_off_midnight_start(client, backend, audit_kwargs, start):
    dates = pd.date_range("2023-12-31", periods=5)
    df = backend(pd.DataFrame({"unique_id": "a", "ds": dates[[1, 2, 4]], "y": 1}))
    _, failures, _ = client.audit_data(df, start=start, **audit_kwargs)
    assert list(failures["D002"]["ds"]) == list(dates[[0, 3]])


def test_zoned_end_on_dates(client, backend, audit_kwargs):
    dates = pd.date_range("2024-01-01", periods=6)
    df = backend(pd.DataFrame({"unique_id": "a", "ds": dates[[0, 1, 5]], "y": 1}))
    if backend is not pd.DataFrame:
        df = df.with_columns(df["ds"].dt.date())
    _, failures, _ = client.audit_data(
        df, end="2024-01-04T23:00:00-05:00", **audit_kwargs
    )
    assert [pd.Timestamp(d) for d in failures["D002"]["ds"]] == list(dates[2:5])


@pytest.mark.parametrize("bound", ["start", "end"])
def test_nonexistent_bound(client, backend, bound):
    zone = "America/New_York"
    df = backend(pd.DataFrame({
        "unique_id": ["a"], "ds": [pd.Timestamp("2024-03-10", tz=zone)], "y": [1],
    }))
    freq = "h" if backend is pd.DataFrame else "1h"
    with pytest.raises(
        ValueError, match="2024-03-10 02:30.*does not exist in America/New_York"
    ):
        client.audit_data(df, freq=freq, **{bound: "2024-03-10T02:30"})


@pytest.mark.parametrize(
    "start, freq, interval",
    [("2024-03-08", "D", "1d"), ("2024-03-10", "h", "1h"), ("2024-11-03", "h", "1h")],
)
def test_missing_dates_across_dst(client, backend, start, freq, interval):
    dates = pd.date_range(start, periods=5, freq=freq, tz="America/New_York")
    df = backend(
        pd.DataFrame({"unique_id": ["a"] * 3, "ds": dates[[0, 1, 3]], "y": [1, 2, 3]})
    )
    _, failures, _ = client.audit_data(
        df, freq=freq if backend is pd.DataFrame else interval,
        start=start, end=dates[-1].isoformat(),
    )
    missing = failures["D002"]
    if isinstance(missing, pd.DataFrame):
        missing = missing.reset_index(drop=True)
    expected = pd.DataFrame({"unique_id": ["a", "a"], "ds": dates[[2, 4]]})
    assert missing.equals(backend(expected))


@pytest.mark.parametrize(
    "start, expected_utc_hours",
    [("2024-11-03T01:00", [5, 6]), (datetime(2024, 11, 3, 1, fold=1), [6])],
    ids=["first-occurrence", "second-occurrence"],
)
def test_ambiguous_start_at_fall_back(client, backend, start, expected_utc_hours):
    dates = pd.date_range("2024-11-03", periods=5, freq="h", tz="America/New_York")
    df = backend(pd.DataFrame({"unique_id": "a", "ds": dates[[0, 3, 4]], "y": 1}))
    _, failures, _ = client.audit_data(
        df, freq="h" if backend is pd.DataFrame else "1h",
        start=start, end=dates[-1].isoformat(),
    )
    assert [stamp.astimezone(timezone.utc) for stamp in failures["D002"]["ds"]] == [
        datetime(2024, 11, 3, hour, tzinfo=timezone.utc) for hour in expected_utc_hours
    ]


def test_clean_malformed_leading_zero_report(client, backend):
    df = backend(pd.DataFrame({"unique_id": ["a"], "ds": [1], "y": [1]}))
    with pytest.raises(ValueError, match="^Error removing leading zeros V002:"):
        client.clean_data(
            df, {}, {"V002": backend(pd.DataFrame())}, freq=1, clean_case_specific=True
        )


@pytest.mark.parametrize(
    "rows",
    [[1, 2, 3], [2, 3], [3, 2, 1, 0]],
    ids=["tail-three", "tail-two", "reversed"],
)
def test_clean_leading_zeros_after_frame_changes(client, backend, rows):
    source = pd.DataFrame(
        {"unique_id": ["a"] * 4, "ds": [1, 2, 3, 4], "y": [0.0, 0.0, 5.0, 6.0]}
    )
    _, failures, cases = client.audit_data(backend(source), freq=1)
    changed = backend(source.iloc[rows].reset_index(drop=True))
    cleaned, passed, failures, cases = client.clean_data(
        changed, failures, cases, freq=1, clean_case_specific=True
    )
    assert sorted(zip(cleaned["ds"], cleaned["y"])) == [(3, 5.0), (4, 6.0)]
    assert passed and not failures and not cases


def test_clean_leading_zeros_after_duplicate_aggregation(client, backend):
    df = backend(pd.DataFrame({
        "unique_id": ["a"] * 5,
        "ds": [1, 1, 2, 3, 4],
        "y": [0.0, 0.0, 0.0, 5.0, -1.0],
    }))
    _, failures, cases = client.audit_data(df, freq=1)
    cleaned, passed, failures, cases = client.clean_data(
        df, failures, cases, freq=1, clean_case_specific=True, agg_dict={"y": "sum"}
    )
    assert sorted(zip(cleaned["ds"], cleaned["y"])) == [(3, 5.0), (4, 0.0)]
    assert passed and not failures and not cases


@pytest.mark.parametrize("method", ["audit_data", "clean_data"])
@pytest.mark.parametrize("kind", ["list", "lazyframe"])
def test_unsupported_frame(client, method, kind):
    df = [] if kind == "list" else pytest.importorskip("polars").LazyFrame()
    with pytest.raises(ValueError) as error:
        if method == "audit_data":
            client.audit_data(df, freq=1)
        else:
            client.clean_data(df, {}, {}, freq=1)
    assert str(error.value) == f"Dataframe type {type(df)} is not supported yet."
