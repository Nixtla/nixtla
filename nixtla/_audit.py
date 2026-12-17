"""Data quality checks and repairs, run entirely on the caller's machine.

Five named checks -- D001 duplicate rows, D002 missing dates, F001 categorical
columns, V001 negative values, V002 leading zeros -- plus the repairs for them.
`audit_data` reports what it finds, `clean_data` fixes it and re-audits.

Nothing here touches the API: `NixtlaClient.audit_data` and
`NixtlaClient.clean_data` are the documented entry points, but they only forward
to these functions.
"""

import datetime
from enum import Enum
from typing import Callable, Optional, Union

import narwhals as nw
import pandas as pd
from utilsforecast.compat import DataFrame, pl, pl_DataFrame
from utilsforecast.preprocessing import fill_gaps
from utilsforecast.validation import ensure_time_dtype, validate_freq

from ._http import logger
from ._types import AnyDFType, _Freq


class AuditDataSeverity(Enum):
    """Enum class to indicate audit data severity levels"""

    FAIL = "Fail"  # Indicates a critical issue that requires immediate attention
    CASE_SPECIFIC = "Case Specific"  # Indicates an issue that may be acceptable in specific contexts
    PASS = "Pass"  # Indicates that the data is acceptable


def _row_report(
    rows: AnyDFType, severity: AuditDataSeverity
) -> tuple[AuditDataSeverity, AnyDFType]:
    if len(rows):
        return severity, rows
    return AuditDataSeverity.PASS, type(rows)()


def _audit_duplicate_rows(
    df: AnyDFType,
    id_col: str = "unique_id",
    time_col: str = "ds",
) -> tuple[AuditDataSeverity, AnyDFType]:
    frame = nw.from_native(df, eager_only=True)
    rows = frame.filter(frame.select(id_col, time_col).is_duplicated())
    return _row_report(rows.to_native(), AuditDataSeverity.FAIL)


def _time_bound(bound, zone, daily, date_only=False):
    if not isinstance(bound, (datetime.date, str)) or bound in ("global", "per_serie"):
        return bound
    stamp = pd.Timestamp(bound)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert(zone)  # None converts to UTC and removes the zone.
    elif zone is not None:
        # A naive bound denotes local time. Use the first occurrence at fall-back.
        localized = stamp.tz_localize(zone, ambiguous=not stamp.fold, nonexistent="NaT")
        if pd.isna(localized):
            raise ValueError(f"{stamp} does not exist in {zone}.")
        stamp = localized
    if date_only:
        return stamp.date()
    return stamp.normalize() if daily else stamp


def _pandas_zoned_grid(df, freq, id_col, time_col, start, end):
    # fill_gaps builds its pandas grid in UTC. Calendar days must advance in
    # the series' zone so that midnight stays midnight across a DST change.
    times = df[time_col]
    validate_freq(times, freq)
    daily = isinstance(pd.tseries.frequencies.to_offset(freq), pd.offsets.Day)
    limits = df.groupby(id_col, observed=True)[time_col].agg(["min", "max"])
    if start == "global":
        limits["min"] = limits["min"].min()
    elif start != "per_serie":
        limits["min"] = _time_bound(start, times.dt.tz, daily)
    if end == "global":
        limits["max"] = limits["max"].max()
    elif end != "per_serie":
        limits["max"] = _time_bound(end, times.dt.tz, daily)
    ranges = [
        pd.date_range(lo, hi, freq=freq)
        for lo, hi in limits.itertuples(index=False, name=None)
    ]
    grid = pd.Series(ranges, index=limits.index, name=time_col).explode().dropna()
    return grid.astype(times.dtype).reset_index()


def _polars_zoned_grid(df, freq, id_col, time_col, start, end):
    # Older Polars versions infer UTC from Python scalars. Keep the column's
    # zone when generating calendar intervals across daylight saving changes.
    dtype = df.schema[time_col]
    validate_freq(df[time_col], freq)
    limits = (
        df.select(series=id_col, time=time_col)
        .group_by("series")
        .agg(lower=pl.col("time").min(), upper=pl.col("time").max())
        .sort("series")
    )
    lower = pl.col("lower")
    upper = pl.col("upper")
    if start == "global":
        lower = lower.min()
    elif start != "per_serie":
        lower = pl.lit(start).cast(dtype)
    if end == "global":
        upper = upper.max()
    elif end != "per_serie":
        upper = pl.lit(end).cast(dtype)
    dates = pl.datetime_ranges(
        lower, upper, interval=freq, time_unit=dtype.time_unit, time_zone=dtype.time_zone
    )
    return (
        limits.select(pl.col("series").alias(id_col), dates.alias(time_col))
        .explode(time_col)
        .drop_nulls(time_col)
    )


def _audit_missing_dates(
    df: AnyDFType,
    freq: _Freq,
    id_col: str = "unique_id",
    time_col: str = "ds",
    start: Union[str, int, datetime.date, datetime.datetime] = "per_serie",
    end: Union[str, int, datetime.date, datetime.datetime] = "global",
) -> tuple[AuditDataSeverity, AnyDFType]:
    df = ensure_time_dtype(df, time_col=time_col)
    keys = [id_col, time_col]
    if isinstance(df, pd.DataFrame):
        if isinstance(df[time_col].dtype, pd.DatetimeTZDtype):
            complete = _pandas_zoned_grid(df, freq, id_col, time_col, start, end)
        else:
            complete = fill_gaps(
                df, freq=freq, id_col=id_col, time_col=time_col, start=start, end=end
            )
        # The public Pandas report includes the index labels from the outer merge.
        merged = pd.merge(complete, df, on=keys, how="outer", indicator=True)
        missing = merged.query("_merge == 'left_only'")[keys]
    else:
        dtype = nw.from_native(df).schema[time_col]
        if dtype == nw.Date or isinstance(dtype, nw.Datetime):
            zone = dtype.time_zone if isinstance(dtype, nw.Datetime) else None
            daily = isinstance(freq, str) and freq.endswith("d") and freq[:-1].isdigit()
            start = _time_bound(start, zone, daily, date_only=dtype == nw.Date)
            end = _time_bound(end, zone, daily, date_only=dtype == nw.Date)
        if isinstance(dtype, nw.Datetime) and dtype.time_zone:
            complete = _polars_zoned_grid(df, freq, id_col, time_col, start, end)
        else:
            complete = fill_gaps(
                df, freq=freq, id_col=id_col, time_col=time_col, start=start, end=end
            )
        grid = nw.from_native(complete).select(id_col, nw.col(time_col).cast(dtype))
        missing = grid.join(
            nw.from_native(df).select(keys), on=keys, how="anti"
        ).to_native()
    return _row_report(missing, AuditDataSeverity.FAIL)


def _audit_categorical_variables(
    df: AnyDFType,
    id_col: str = "unique_id",
    time_col: str = "ds",
) -> tuple[AuditDataSeverity, AnyDFType]:
    if isinstance(df, pd.DataFrame):
        # Check categorical variables in df except id_col and time_col
        categorical_cols = (
            df.select_dtypes(include=["category", "object"])
            .columns.drop([id_col, time_col], errors="ignore")
            .tolist()
        )
    else:
        schema = nw.from_native(df).schema
        categorical_cols = [
            col
            for col, dtype in schema.items()
            if col not in (id_col, time_col)
            and dtype in (nw.String, nw.Categorical, nw.Enum, nw.Object)
        ]
    if categorical_cols:
        return AuditDataSeverity.FAIL, df[categorical_cols]
    return AuditDataSeverity.PASS, type(df)()


def _cutoff_column(id_col: str, time_col: str) -> str:
    name = f"first_nonzero_{time_col}"
    while name in (id_col, "first_index", "first_nonzero_index"):
        name += "_"
    return name


def _audit_leading_zeros(
    df: AnyDFType,
    id_col: str = "unique_id",
    time_col: str = "ds",
    target_col: str = "y",
) -> tuple[AuditDataSeverity, AnyDFType]:
    ordered = (
        nw.from_native(df)
        .select(series=nw.col(id_col), time=nw.col(time_col), value=nw.col(target_col))
        .with_row_index("row")
        .sort(["series", "time", "row"])
    )
    first = ordered.group_by("series").agg(first_index=nw.col("row").first())
    # Pandas nullable targets ignore pd.NA. Polars treats null like a float NaN.
    nonzero = (nw.col("value") != 0).fill_null(isinstance(df, pl_DataFrame))
    cutoff_col = _cutoff_column(id_col, time_col)
    starts = ordered.filter(nonzero).group_by("series").agg(
        first_nonzero_index=nw.col("row").first(),
        **{cutoff_col: nw.col("time").first()},
    )
    leading_zeros_df = (
        first.join(starts, on="series", how="inner")
        .filter(nw.col("first_index") != nw.col("first_nonzero_index"))
        .sort("series")
        .rename({"series": id_col})
        .to_native()
    )
    if isinstance(df, pd.DataFrame):
        # Keep the caller's index labels in the public report.
        for key in ("first_index", "first_nonzero_index"):
            leading_zeros_df[key] = df.index.take(leading_zeros_df[key]).to_flat_index()
        leading_zeros_df = leading_zeros_df.reset_index(drop=True)
    return _row_report(leading_zeros_df, AuditDataSeverity.CASE_SPECIFIC)


def _audit_negative_values(
    df: AnyDFType,
    target_col: str = "y",
) -> tuple[AuditDataSeverity, AnyDFType]:
    rows = nw.from_native(df, eager_only=True).filter(nw.col(target_col) < 0)
    return _row_report(rows.to_native(), AuditDataSeverity.CASE_SPECIFIC)


def audit_data(
    df: AnyDFType,
    freq: _Freq,
    id_col: str = "unique_id",
    time_col: str = "ds",
    target_col: str = "y",
    start: Union[str, int, datetime.date, datetime.datetime] = "per_serie",
    end: Union[str, int, datetime.date, datetime.datetime] = "global",
) -> tuple[bool, dict[str, DataFrame], dict[str, DataFrame]]:
    """Audit data quality.

    Args:
        df (pandas or polars DataFrame): The dataframe to be audited.
        freq (str, int or pandas offset): Frequency of the timestamps.
            For pandas timestamps, use a [pandas offset](https://pandas.pydata.org/pandas-docs/stable/user_guide/timeseries.html#offset-aliases) such as "D".
            For Polars timestamps, use a Polars interval such as "1d".
            Use an integer for integer time steps.
        id_col (str): Column that identifies each series. Defaults to
            'unique_id'.
        time_col (str): Column that identifies each timestep, its values
            can be timestamps or integers. Defaults to 'ds'.
        target_col (str): Column that contains the target. Defaults to 'y'.
        start (Union[str, int, datetime.date, datetime.datetime], optional):
            Initial timestamp for the series.
                * 'per_serie' uses each series first timestamp
                * 'global' uses the first timestamp seen in the data
                * Can also be a specific timestamp or integer,
                e.g. '2000-01-01', 2000 or datetime(2000, 1, 1)
            , by default "per_serie"
        end (Union[str, int, datetime.date, datetime.datetime], optional):
            Final timestamp for the series.
                * 'per_serie' uses each series last timestamp
                * 'global' uses the last timestamp seen in the data
                * Can also be a specific timestamp or integer,
                e.g. '2000-01-01', 2000 or datetime(2000, 1, 1)
            , by default "global"

    Returns:
        tuple[bool, dict[str, DataFrame], dict[str, DataFrame]]:
            Tuple containing:
            - bool: True if all tests pass, False otherwise
            - dict: Dictionary mapping test IDs to error DataFrames for failed
                    tests or None if the test could not be performed.
            - dict: Dictionary mapping test IDs to error DataFrames for
                    case-specific tests.

            Test IDs:
            - D001: Test for duplicate rows
            - D002: Test for missing dates
            - F001: Test for presence of categorical feature columns
            - V001: Test for negative values
            - V002: Test for leading zeros
    """
    if not isinstance(df, (pd.DataFrame, pl_DataFrame)):
        raise ValueError(f"Dataframe type {type(df)} is not supported yet.")
    df = ensure_time_dtype(df, time_col=time_col)

    logger.info("Running data quality tests...")
    pass_D001, error_df_D001 = _audit_duplicate_rows(df, id_col, time_col)
    pass_D002, error_df_D002 = AuditDataSeverity.FAIL, None
    if pass_D001 != AuditDataSeverity.FAIL:
        # If data has duplicate rows, missing dates can not be added by fill_gaps.
        # Duplicate rows issue needs to be resolved first.
        pass_D002, error_df_D002 = _audit_missing_dates(
            df, freq, id_col, time_col, start, end
        )
    pass_F001, error_df_F001 = _audit_categorical_variables(df, id_col, time_col)
    pass_V001, error_df_V001 = _audit_negative_values(df, target_col)
    pass_V002, error_df_V002 = _audit_leading_zeros(
        df, id_col, time_col, target_col
    )

    fail_dict, case_specific_dict = {}, {}
    test_ids = ["D001", "D002", "F001", "V001", "V002"]
    pass_vals = [pass_D001, pass_D002, pass_F001, pass_V001, pass_V002]
    error_dfs = [
        error_df_D001,
        error_df_D002,
        error_df_F001,
        error_df_V001,
        error_df_V002,
    ]
    all_pass = True

    for test_id, pass_val, error_df in zip(test_ids, pass_vals, error_dfs):
        # Only include errors for failed or case specific tests
        if pass_val == AuditDataSeverity.FAIL:
            all_pass = False
            if error_df is not None:
                logger.warning(
                    f"Failure {test_id} detected with critical severity."
                )
            else:
                logger.warning(f"Test {test_id} could not be performed.")
            fail_dict[test_id] = error_df

        if pass_val == AuditDataSeverity.CASE_SPECIFIC:
            all_pass = False
            logger.warning(
                f"Failure {test_id} detected which could cause issue depending on the use case."
            )
            case_specific_dict[test_id] = error_df

    if all_pass:
        logger.info("All checks passed...")
    return all_pass, fail_dict, case_specific_dict


def _polars_aggregation(col, rule, dtype):
    values = pl.col(col)
    if callable(rule):
        # Collect the original values for the caller's Series function.
        return values
    if rule == "size":
        return values.len()
    if dtype.is_float():
        values = values.fill_nan(None)
    values = values.drop_nulls()
    reductions = {
        "count": values.count,
        "first": values.first,
        "last": values.last,
        "max": values.max,
        "mean": values.mean,
        "median": values.median,
        "min": values.min,
        "nunique": values.n_unique,
        "std": values.std,
        "sum": values.sum,
        "var": values.var,
    }
    if rule not in reductions:
        raise ValueError(
            f"Unsupported aggregation {rule!r} for column {col!r}. "
            "Use a callable for a custom aggregation."
        )
    return reductions[rule]()


def clean_data(
    df: AnyDFType,
    fail_dict: dict[str, DataFrame],
    case_specific_dict: dict[str, DataFrame],
    freq: _Freq,
    id_col: str = "unique_id",
    time_col: str = "ds",
    target_col: str = "y",
    clean_case_specific: bool = False,
    agg_dict: Optional[dict[str, Union[str, Callable]]] = None,
) -> tuple[AnyDFType, bool, dict[str, DataFrame], dict[str, DataFrame]]:
    """Clean the data. This should be run after running `audit_data`.

    Args:
        df (AnyDFType): The dataframe to be cleaned
        fail_dict (dict[str, DataFrame]): The failure dictionary from the
            audit_data method.
        case_specific_dict (dict[str, DataFrame]): The case specific
            dictionary from the audit_data method.
        freq (str, int or pandas offset): Frequency of the timestamps.
            For pandas timestamps, use a [pandas offset](https://pandas.pydata.org/pandas-docs/stable/user_guide/timeseries.html#offset-aliases) such as "D".
            For Polars timestamps, use a Polars interval such as "1d".
            Use an integer for integer time steps.
        id_col (str): Column that identifies each series. Defaults to
            'unique_id'.
        time_col (str): Column that identifies each timestep, its values
            can be timestamps or integers. Defaults to 'ds'.
        target_col (str): Column that contains the target. Defaults to 'y'.
        clean_case_specific (bool, optional): If True, clean case
            specific issues. Defaults to False.
        agg_dict (Optional[dict[str, Union[str, Callable]]], optional):
            The aggregation methods to use when there are duplicate rows (D001),
            by default None

    Returns:
        tuple[AnyDFType, bool, dict[str, DataFrame], dict[str, DataFrame]]:
            Tuple containing:
            - AnyDFType: The cleaned dataframe
            - The three outputs from audit_data that are run at the end of cleansing.

    Raises:
        ValueError: Any exceptions during the cleaning process.
    """
    if not isinstance(df, (pd.DataFrame, pl_DataFrame)):
        raise ValueError(f"Dataframe type {type(df)} is not supported yet.")
    df = ensure_time_dtype(df, time_col=time_col)
    logger.info("Running data cleansing...")

    leading = (
        case_specific_dict.get("V002") if case_specific_dict and clean_case_specific else None
    )
    cutoff_col = _cutoff_column(id_col, time_col)
    try:
        if leading is not None and cutoff_col not in leading.columns:
            # Legacy reports have only labels or positions. Recompute cutoffs for the
            # reported IDs before aggregation, gap filling or negative-value repair.
            flagged = nw.from_native(df).join(
                nw.from_native(leading).select(id_col), on=id_col, how="semi"
            )
            _, leading = _audit_leading_zeros(flagged.to_native(), id_col, time_col, target_col)
    except Exception as e:
        raise ValueError(f"Error removing leading zeros V002: {e}") from e

    if fail_dict:
        if "D001" in fail_dict:
            try:
                logger.info("Fixing D001: Cleaning duplicate rows...")

                if agg_dict is None:
                    raise ValueError(
                        "agg_dict must be provided to resolve D001 failure."
                    )

                # Get all columns except id_col and time_col
                other_cols = [
                    col for col in df.columns if col not in [id_col, time_col]
                ]

                # Verify all columns have aggregation rules
                missing_cols = [col for col in other_cols if col not in agg_dict]
                if missing_cols:
                    raise ValueError(
                        f"D001: Missing aggregation rules for columns: {missing_cols}. "
                        "Please provide aggregation rules for all columns in agg_dict."
                    )
                keys = [id_col, time_col]
                if isinstance(df, pd.DataFrame):
                    df = df.groupby(keys, as_index=False).agg(agg_dict)
                else:
                    schema = df.schema
                    df = df.group_by(keys, maintain_order=True).agg(
                        _polars_aggregation(col, rule, schema[col])
                        for col, rule in agg_dict.items()
                    )
                    df = df.with_columns(
                        pl.Series(col, [rule(values) for values in df[col]])
                        for col, rule in agg_dict.items()
                        if callable(rule)
                    )
            except Exception as e:
                raise ValueError(f"Error cleaning duplicate rows D001: {e}")
        if "D002" in fail_dict:
            try:
                missing = fail_dict.get("D002")
                if missing is None:
                    logger.warning(
                        "D002: Missing dates could not be checked by audit_data. "
                        "Hence not filling missing dates..."
                    )
                else:
                    logger.info("Fixing D002: Filling missing dates...")
                    df = nw.concat(
                        [nw.from_native(df), nw.from_native(missing)], how="diagonal"
                    ).to_native()
            except Exception as e:
                raise ValueError(f"Error filling missing dates D002: {e}")

    if case_specific_dict and clean_case_specific:
        if "V001" in case_specific_dict:
            try:
                logger.info("Fixing V001: Removing negative values...")
                if isinstance(df, pd.DataFrame):
                    df.loc[df[target_col] < 0, target_col] = 0
                else:
                    df = (
                        nw.from_native(df)
                        .with_columns(nw.col(target_col).clip(0))
                        .to_native()
                    )
            except Exception as e:
                raise ValueError(f"Error removing negative values V001: {e}")

        if leading is not None and len(leading):
            try:
                logger.info("Fixing V002: Removing leading zeros...")
                cutoffs = nw.from_native(leading).select(
                    series=nw.col(id_col), cutoff=nw.col(cutoff_col)
                )
                frame = nw.from_native(df)
                rows = frame.select(
                    series=nw.col(id_col), time=nw.col(time_col)
                ).with_row_index("row")
                early = rows.join(cutoffs, on="series", how="inner").filter(
                    nw.col("time") < nw.col("cutoff")
                )
                df = frame.filter(~rows["row"].is_in(early["row"].to_numpy())).to_native()
            except Exception as e:
                raise ValueError(f"Error removing leading zeros V002: {e}")

    # Run data quality checks on the cleaned data
    all_pass, error_dfs, case_specific_dfs = audit_data(
        df=df, freq=freq, id_col=id_col, time_col=time_col, target_col=target_col
    )

    return df, all_pass, error_dfs, case_specific_dfs
