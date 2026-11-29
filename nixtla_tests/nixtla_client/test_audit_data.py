import pandas as pd

import pytest

from nixtla import NixtlaClient


@pytest.fixture
def client():
    """`audit_data` and `clean_data` never reach the API, so this needs no
    credentials -- unlike the shared `custom_client` fixture these tests used to
    take, which also deletes fine-tuned models on teardown."""
    return NixtlaClient(api_key="dummy", base_url="http://localhost")


def test_audit_data_all_pass(client, df_ok, common_kwargs):
    all_pass, fail_dfs, case_specific_dfs = client.audit_data(
        df=df_ok, **common_kwargs
    )
    assert all_pass
    assert len(fail_dfs) == 0
    assert len(case_specific_dfs) == 0


def test_audit_data_with_duplicates(
    client, df_with_duplicates_set2, common_kwargs
):
    all_pass, fail_dfs, case_specific_dfs = client.audit_data(
        df=df_with_duplicates_set2, **common_kwargs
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
    client, df_with_duplicates_set2, common_kwargs
):
    all_pass, fail_dfs, case_specific_dfs = client.audit_data(
        df=df_with_duplicates_set2, **common_kwargs
    )
    cleaned_df, all_pass, fail_dfs, case_specific_dfs = client.clean_data(
        df=df_with_duplicates_set2,
        fail_dict=fail_dfs,
        case_specific_dict=case_specific_dfs,
        agg_dict={"y": "sum"},
        **common_kwargs
    )
    assert all_pass
    assert len(fail_dfs) == 0
    assert len(case_specific_dfs) == 0
    assert len(cleaned_df) == 3


def test_clean_data_raises_valueerror(
    client, df_with_duplicates_set2, common_kwargs
):
    _, fail_dfs, case_specific_dfs = client.audit_data(
        df=df_with_duplicates_set2, **common_kwargs
    )
    with pytest.raises(
        ValueError, match="agg_dict must be provided to resolve D001 failure."
    ):
        client.clean_data(
            df=df_with_duplicates_set2,
            fail_dict=fail_dfs,
            case_specific_dict=case_specific_dfs,
            **common_kwargs
        )


def test_audit_data_with_missing_dates(
    client, df_with_missing_dates, common_kwargs
):
    all_pass, fail_dfs, case_specific_dfs = client.audit_data(
        df=df_with_missing_dates, **common_kwargs
    )
    assert not all_pass
    assert len(case_specific_dfs) == 0
    assert len(fail_dfs) == 1
    assert "D002" in fail_dfs
    assert len(fail_dfs["D002"]) == 2  # Two missing dates should be returned


def test_clean_data_with_missing_dates(
    client, df_with_missing_dates, common_kwargs
):
    # First audit to get fail_dfs and case_specific_dfs
    _, fail_dfs, case_specific_dfs = client.audit_data(
        df=df_with_missing_dates, **common_kwargs
    )
    cleaned_df, all_pass, fail_dfs, case_specific_dfs = client.clean_data(
        df=df_with_missing_dates,
        fail_dict=fail_dfs,
        case_specific_dict=case_specific_dfs,
        agg_dict={"y": "sum"},
        **common_kwargs
    )
    assert all_pass
    assert len(fail_dfs) == 0
    assert len(case_specific_dfs) == 0
    assert len(cleaned_df) == 6  # Two missing rows added.
    assert pd.to_datetime("2023-01-02") in pd.to_datetime(cleaned_df["ds"]).values


def test_audit_data_with_duplicates_and_missing_dates(
    client, df_with_duplicates_and_missing_dates, common_kwargs
):
    all_pass, fail_dfs, case_specific_dfs = client.audit_data(
        df=df_with_duplicates_and_missing_dates, **common_kwargs
    )
    assert not all_pass
    assert len(case_specific_dfs) == 0
    assert len(fail_dfs) == 2
    assert "D001" in fail_dfs
    assert len(fail_dfs["D001"]) == 2  # The two duplicate rows should be returned
    assert "D002" in fail_dfs
    assert fail_dfs["D002"] is None  # D002 can not be run with duplicates


def test_clean_data_with_duplicates_and_missing_dates(
    client, df_with_duplicates_and_missing_dates, common_kwargs
):
    # First audit to get fail_dfs and case_specific_dfs
    _, fail_dfs, case_specific_dfs = client.audit_data(
        df=df_with_duplicates_and_missing_dates, **common_kwargs
    )

    # Clean Data (pass 1 will clear the duplicates)
    cleaned_df, all_pass, fail_dfs, case_specific_dfs = client.clean_data(
        df=df_with_duplicates_and_missing_dates,
        fail_dict=fail_dfs,
        case_specific_dict=case_specific_dfs,
        agg_dict={"y": "sum"},
        **common_kwargs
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
        **common_kwargs
    )
    assert all_pass
    assert len(fail_dfs) == 0
    assert len(case_specific_dfs) == 0
    # Two duplicates rows consolidated into one plus one missing row added.
    assert len(cleaned_df) == 5


def test_audit_data_with_cat_columns(client, df_with_cat_columns, common_kwargs):
    all_pass, fail_dfs, case_specific_dfs = client.audit_data(
        df=df_with_cat_columns, **common_kwargs
    )
    assert not all_pass
    assert len(case_specific_dfs) == 0
    assert len(fail_dfs) == 1
    assert "F001" in fail_dfs
    assert fail_dfs["F001"].shape[1] == 2  # Should return both categorical columns


def test_audit_data_with_negative_vals(client, df_negative_vals, common_kwargs):
    all_pass, fail_dfs, case_specific_dfs = client.audit_data(
        df=df_negative_vals, **common_kwargs
    )
    assert not all_pass
    assert len(fail_dfs) == 0
    assert len(case_specific_dfs) == 1
    assert "V001" in case_specific_dfs
    assert case_specific_dfs["V001"].shape[0] == 3  # should return all negative values


def test_clean_data_with_negative_vals_without_cleaning_case_specific(
    client, df_negative_vals, common_kwargs
):
    _, fail_dfs, case_specific_dfs = client.audit_data(
        df=df_negative_vals, **common_kwargs
    )
    _, all_pass, fail_dfs, case_specific_dfs = client.clean_data(
        df=df_negative_vals,
        fail_dict=fail_dfs,
        case_specific_dict=case_specific_dfs,
        # clean_case_specific=False, # Default
        **common_kwargs
    )
    assert not all_pass
    assert len(fail_dfs) == 0
    assert len(case_specific_dfs) == 1
    assert "V001" in case_specific_dfs
    assert case_specific_dfs["V001"].shape[0] == 3  # should return all negative values


def test_clean_data_with_negative_vals_cleaning_case_specific(
    client, df_negative_vals, common_kwargs
):
    _, fail_dfs, case_specific_dfs = client.audit_data(
        df=df_negative_vals, **common_kwargs
    )
    cleaned_df, all_pass, fail_dfs, case_specific_dfs = client.clean_data(
        df=df_negative_vals,
        fail_dict=fail_dfs,
        case_specific_dict=case_specific_dfs,
        clean_case_specific=True,
        **common_kwargs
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
        **common_kwargs
    )

    assert all_pass
    assert len(fail_dfs) == 0
    assert len(case_specific_dfs) == 0


def test_audit_data_leading_zeros(client, common_kwargs, df_leading_zeros_set2):
    all_pass, fail_dfs, case_specific_dfs = client.audit_data(
        df=df_leading_zeros_set2, **common_kwargs
    )
    assert not all_pass
    assert len(fail_dfs) == 0
    assert len(case_specific_dfs) == 1
    assert "V002" in case_specific_dfs
    assert (
        case_specific_dfs["V002"].shape[0] == 2
    )  # should return ids with leading zeros


def test_clean_data_leading_zeroes_without_cleaning_case_specific(
    client, common_kwargs, df_leading_zeros_set2
):
    _, fail_dfs, case_specific_dfs = client.audit_data(
        df=df_leading_zeros_set2, **common_kwargs
    )
    _, all_pass, fail_dfs, case_specific_dfs = client.clean_data(
        df=df_leading_zeros_set2,
        fail_dict=fail_dfs,
        case_specific_dict=case_specific_dfs,
        # clean_case_specific=False,  # Default
        **common_kwargs
    )
    assert not all_pass
    assert len(fail_dfs) == 0
    assert len(case_specific_dfs) == 1
    assert "V002" in case_specific_dfs
    assert (
        case_specific_dfs["V002"].shape[0] == 2
    )  # should return ids with leading zeros


def test_clean_data_with_cleaning_case_specific(
    client, common_kwargs, df_leading_zeros_set2
):
    _, fail_dfs, case_specific_dfs = client.audit_data(
        df=df_leading_zeros_set2, **common_kwargs
    )
    cleaned_df, all_pass, fail_dfs, case_specific_dfs = client.clean_data(
        df=df_leading_zeros_set2,
        fail_dict=fail_dfs,
        case_specific_dict=case_specific_dfs,
        clean_case_specific=True,
        **common_kwargs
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
    assert cases["V002"].columns == ["unique_id", "first_index", "first_nonzero_index"]
    assert cases["V002"].rows() == [("a", 2, 4)]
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
        {"unique_id": "a", "first_index": 25, "first_nonzero_index": 13}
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


def test_pandas_clean_reaudits_custom_target(client):
    df = pd.DataFrame({"unique_id": ["a", "a"], "ds": [1, 1], "sales": [-1, -2]})
    args = dict(freq=1, target_col="sales")
    _, fail, cases = client.audit_data(df, **args)
    cleaned, passed, fail, cases = client.clean_data(
        df, fail, cases, agg_dict={"sales": "sum"}, **args
    )
    assert not passed and not fail
    assert cleaned["sales"].tolist() == [-3]
    pd.testing.assert_frame_equal(cases["V001"], cleaned)
