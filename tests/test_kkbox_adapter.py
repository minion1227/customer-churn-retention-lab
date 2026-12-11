"""KKBox adapter on three hand-written members with known churn dates (no Kaggle download needed)."""

from __future__ import annotations

import pandas as pd

from churnlab.data.kkbox import TABLES, convert

TX = """msno,payment_method_id,payment_plan_days,plan_list_price,actual_amount_paid,is_auto_renew,transaction_date,membership_expire_date,is_cancel
renews,41,30,149,149,1,20160101,20160131,0
renews,41,30,149,149,1,20160201,20160302,0
gap,41,30,149,149,0,20160101,20160131,0
gap,41,30,149,149,0,20160315,20160414,0
recent,41,30,149,149,1,20170301,20170331,0
"""
MEMBERS = """msno,city,bd,gender,registered_via,registration_init_time
renews,1,0,,7,20150101
gap,5,28,male,9,20151201
"""
LOGS = """msno,date,num_25,num_50,num_75,num_985,num_100,num_unq,total_secs
renews,20160110,1,0,0,0,5,6,1500.0
renews,20160111,0,0,0,0,0,0,0.0
gap,20160105,2,1,0,0,3,5,900.0
"""


def test_convert_maps_kkbox_onto_project_schema(tmp_path):
    kk, out = tmp_path / "kk", tmp_path / "out"
    kk.mkdir()
    (kk / "transactions.csv").write_text(TX)
    (kk / "members_v3.csv").write_text(MEMBERS)
    (kk / "user_logs.csv").write_text(LOGS)

    convert(kk, out, "2017-03-31")
    t = {name: pd.read_parquet(out / f"{name}.parquet") for name in TABLES}

    ids = dict(zip(["gap", "recent", "renews"], range(1, 4), strict=True))  # ROW_NUMBER over msno
    subs = t["subscriptions"].set_index("account_id")
    # last paid-through date, no renewal afterwards -> churned at that date
    assert pd.Timestamp(subs.loc[ids["renews"], "end_date"]) == pd.Timestamp("2016-03-02")
    # renewal arrived 43 days after expiry (> 30-day grace) -> FIRST lapse is the churn date
    assert pd.Timestamp(subs.loc[ids["gap"], "end_date"]) == pd.Timestamp("2016-01-31")
    # grace window not yet observable before data_end -> censored, not churned
    assert pd.isna(subs.loc[ids["recent"], "end_date"])

    # zero-listening days are dropped; tickets cannot be supplied by KKBox
    assert len(t["activity_daily"]) == 2
    assert t["tickets"].empty
    acc = t["accounts"].set_index("account_id")
    assert acc.loc[ids["gap"], "acquisition_channel"] == "registered_via_9"
    assert acc.loc[ids["recent"], "region"] == "city_unknown"  # no members row


def test_convert_can_read_spark_daily_activity(tmp_path):
    kk, out, spark = tmp_path / "kk", tmp_path / "out", tmp_path / "spark"
    kk.mkdir()
    (kk / "transactions.csv").write_text(TX)
    (kk / "members_v3.csv").write_text(MEMBERS)
    # the shape spark/kkbox_daily_activity.py writes: partitioned by activity_date, no raw logs needed
    part = spark / "activity_daily" / "activity_date=2016-01-10"
    part.mkdir(parents=True)
    pd.DataFrame(
        {"msno": ["renews"], "sessions": [6], "usage_minutes": [25], "active_users": [1]}
    ).to_parquet(part / "part-0.parquet", index=False)

    convert(kk, out, "2017-03-31", spark_dir=spark)
    act = pd.read_parquet(out / "activity_daily.parquet")
    assert len(act) == 1
    assert pd.Timestamp(act["activity_date"].iloc[0]) == pd.Timestamp("2016-01-10")
    assert act["usage_minutes"].iloc[0] == 25


def test_member_sample_is_fixed_by_salt_and_close_to_the_fraction():
    import duckdb

    from churnlab.data.kkbox import sample_cut

    con = duckdb.connect()
    ids = [f"member{i:06d}" for i in range(40_000)]
    con.execute("CREATE TABLE m AS SELECT * FROM (SELECT UNNEST(?) AS msno)", [ids])
    q = "SELECT msno FROM m WHERE left(md5(? || ':' || msno), 4) < ? ORDER BY msno"
    a = [r[0] for r in con.execute(q, ["salt-a", sample_cut(0.10)]).fetchall()]
    again = [r[0] for r in con.execute(q, ["salt-a", sample_cut(0.10)]).fetchall()]
    other = [r[0] for r in con.execute(q, ["salt-b", sample_cut(0.10)]).fetchall()]
    everyone = con.execute(q, ["salt-a", sample_cut(1.0)]).fetchall()
    assert a == again
    assert abs(len(a) / len(ids) - 0.10) < 0.01
    assert a != other
    assert len(everyone) == len(ids)


def test_first_plan_sets_billing_cycle_and_duplicate_rows_are_dropped(tmp_path):
    kk, out = tmp_path / "kk", tmp_path / "out"
    kk.mkdir()
    head = TX.splitlines()[0]
    first = "upgrader,41,30,149,149,1,20160101,20160131,0"
    later = "upgrader,41,410,1788,1788,1,20160131,20170316,0"
    (kk / "transactions.csv").write_text("\n".join([head, first, later]) + "\n")
    (kk / "transactions_v2.csv").write_text("\n".join([head, later]) + "\n")  # repeated row
    (kk / "members_v3.csv").write_text(MEMBERS)
    (kk / "user_logs.csv").write_text(LOGS)

    convert(kk, out, "2017-03-31")
    acc = pd.read_parquet(out / "accounts.parquet")
    # the later annual plan must not leak into earlier snapshots
    assert acc["billing_cycle"].tolist() == ["monthly"]
    assert len(pd.read_parquet(out / "billing_periods.parquet")) == 2


def test_members_in_the_renewal_grace_window_are_not_scored(tmp_path):
    from churnlab.config import PROJECT_ROOT, load_config
    from churnlab.features.build import build_from_parquet

    kk, out = tmp_path / "kk", tmp_path / "out"
    kk.mkdir()
    head = TX.splitlines()[0]
    rows = [
        # lapses on 2016-01-31, renews 10 days later: inside the grace window, so not a churn
        "late,41,30,149,149,0,20160101,20160131,0",
        "late,41,30,149,149,0,20160210,20160311,0",
        "late,41,30,149,149,0,20160311,20160410,0",
    ]
    (kk / "transactions.csv").write_text("\n".join([head, *rows]) + "\n")
    (kk / "members_v3.csv").write_text(MEMBERS)
    (kk / "user_logs.csv").write_text(LOGS)
    convert(kk, out, "2017-03-31")

    cfg = load_config(PROJECT_ROOT / "configs" / "kkbox.yaml")
    snap = build_from_parquet(cfg, out)
    dates = set(snap["scoring_date"].dt.strftime("%Y-%m-%d"))
    # 2016-02-01 and 2016-02-08 fall in the gap: kept by the raw population only because the member
    # renewed later, so they must not be scored
    assert "2016-02-08" not in dates and "2016-02-01" not in dates
    assert "2016-01-25" in dates and "2016-02-15" in dates
    assert (snap["in_dunning"] == 0).all()
    assert snap.attrs["lapsed_excluded"]["rows_ended_before_monday"] >= 2


def test_rule_variant_for_kkbox_is_opt_in():
    import numpy as np

    from churnlab.models.baseline import DEFAULT_VARIANTS, UsageDropRule, select_rule

    assert "soonest_renewal" not in DEFAULT_VARIANTS
    val = pd.DataFrame(
        {
            "scoring_date": pd.Timestamp("2016-01-04"),
            "account_id": range(6),
            "churn_30d": [1, 1, 0, 0, 0, 0],
            "days_until_renewal": [1, 2, 20, 25, 28, 30],
            "login_days_30": [10] * 6,
            "login_days_prev_30": [10] * 6,
            "usage_minutes_prev_30": [500] * 6,
            "usage_change": [0.0] * 6,
            "usage_change_missing": [0] * 6,
        }
    )
    _, log = select_rule(val, 2)
    assert [r["params"]["variant"] for r in log] == list(DEFAULT_VARIANTS)
    rule, _ = select_rule(val, 2, variants=[*DEFAULT_VARIANTS, "soonest_renewal"])
    assert rule.variant == "soonest_renewal"
    s = UsageDropRule("soonest_renewal").predict_score(val)
    assert np.argsort(-s)[:2].tolist() == [0, 1]


def test_zero_length_plan_gets_a_price_from_what_was_paid(tmp_path):
    kk, out = tmp_path / "kk", tmp_path / "out"
    kk.mkdir()
    head = TX.splitlines()[0]
    # KKBox records some paid renewals with plan length 0 and list price 0
    rows = ["zero,34,0,0,150,1,20160101,20160131,0", "zero,34,30,149,149,1,20160131,20160301,0"]
    (kk / "transactions.csv").write_text("\n".join([head, *rows]) + "\n")
    (kk / "members_v3.csv").write_text(MEMBERS)
    (kk / "user_logs.csv").write_text(LOGS)
    convert(kk, out, "2017-03-31")
    ph = pd.read_parquet(out / "plan_history.parquet").sort_values("effective_from")
    assert ph["mrr"].notna().all()
    assert ph["mrr"].tolist() == [
        150.0,
        149.0,
    ]  # 150 paid for a 30-day period; list price 149 / 30 days
    assert ph["plan"].tolist() == ["0d", "30d"]


def test_same_day_transactions_give_one_period_and_one_plan(tmp_path):
    kk, out = tmp_path / "kk", tmp_path / "out"
    kk.mkdir()
    head = TX.splitlines()[0]
    rows = [  # two purchases on one day with different expiries: as-of joins must not pick at random
        "twice,41,30,149,149,1,20160101,20160131,0",
        "twice,41,90,400,400,0,20160101,20160331,0",
    ]
    (kk / "transactions.csv").write_text("\n".join([head, *rows]) + "\n")
    (kk / "members_v3.csv").write_text(MEMBERS)
    (kk / "user_logs.csv").write_text(LOGS)
    convert(kk, out, "2017-03-31")
    bp = pd.read_parquet(out / "billing_periods.parquet")
    ph = pd.read_parquet(out / "plan_history.parquet")
    assert len(bp) == 1 and pd.Timestamp(bp["period_end"].iloc[0]) == pd.Timestamp("2016-03-31")
    assert bp["amount"].iloc[0] == 549
    assert ph["plan"].tolist() == ["90d"]  # the purchase that set the latest expiry


def test_cohort_can_require_a_members_file_record(tmp_path):
    kk, out = tmp_path / "kk", tmp_path / "out"
    kk.mkdir()
    (kk / "transactions.csv").write_text(TX)
    (kk / "members_v3.csv").write_text(MEMBERS)  # 'recent' has no members row
    (kk / "user_logs.csv").write_text(LOGS)
    convert(kk, out, "2017-03-31", require_member_record=True)
    acc = pd.read_parquet(out / "accounts.parquet")
    assert len(acc) == 2
    assert "region_unknown" not in set(acc["region"]) and "city_unknown" not in set(acc["region"])


def test_auto_renew_and_cancellation_flags_are_point_in_time(tmp_path):
    from churnlab.config import PROJECT_ROOT, load_config
    from churnlab.evaluation.leakage import point_in_time_check
    from churnlab.features.build import build_from_parquet

    kk, out = tmp_path / "kk", tmp_path / "out"
    kk.mkdir()
    head = TX.splitlines()[0]
    rows = [
        # pays for 90 days with auto-renew on, then cancels on Wednesday 2016-02-10
        "quits,41,90,400,400,1,20160101,20160331,0",
        "quits,41,90,400,400,1,20160210,20160331,1",
        # pays by hand (auto-renew off) every month
        "manual,41,30,149,149,0,20160101,20160131,0",
        "manual,41,30,149,149,0,20160131,20160301,0",
        "manual,41,30,149,149,0,20160301,20160331,0",
        # switches plan: cancels and buys a new plan on the same day, so nothing is pending
        "switch,41,30,149,149,1,20160101,20160131,0",
        "switch,41,30,149,149,1,20160120,20160131,1",
        "switch,41,90,400,400,1,20160120,20160420,0",
    ]
    (kk / "transactions.csv").write_text("\n".join([head, *rows]) + "\n")
    members = MEMBERS + "quits,1,0,,7,20150101\nmanual,1,0,,7,20150101\nswitch,1,0,,7,20150101\n"
    (kk / "members_v3.csv").write_text(members)
    (kk / "user_logs.csv").write_text(LOGS)
    convert(kk, out, "2017-03-31")

    ev = pd.read_parquet(out / "member_events.parquet")
    ids = dict(zip(["manual", "quits", "switch"], range(1, 4), strict=True))
    day = pd.to_datetime(ev["event_date"])
    sw = ev[(ev["account_id"] == ids["switch"]) & (day == pd.Timestamp("2016-01-20"))]
    assert sw[["cancelled", "renewed", "auto_renew"]].iloc[0].tolist() == [1, 1, 1]

    cfg = load_config(PROJECT_ROOT / "configs" / "kkbox.yaml")
    snap = build_from_parquet(cfg, out).set_index(["account_id", "scoring_date"])
    q, m, s = ids["quits"], ids["manual"], ids["switch"]
    # the cancellation on 2016-02-10 is unknown on Monday 2016-02-08 ...
    assert snap.loc[(q, pd.Timestamp("2016-02-08")), "auto_renew_on"] == 1
    # ... and known from Monday 2016-02-15, when the member leaves the scored population
    assert (q, pd.Timestamp("2016-02-15")) not in snap.index
    assert snap.attrs["pending_cancel_excluded"]["rows"] >= 1
    assert snap.loc[(m, pd.Timestamp("2016-02-08")), "auto_renew_on"] == 0
    assert (s, pd.Timestamp("2016-02-01")) in snap.index  # a plan switch is not a cancellation
    assert (snap["pending_cancel"] == 0).all()

    import duckdb

    con = duckdb.connect()  # as the benchmark loads them: DATE columns become datetime64
    tables = {n: con.read_parquet((out / f"{n}.parquet").as_posix()).df() for n in TABLES}
    dates = [pd.Timestamp(d) for d in ("2016-02-08", "2016-02-15", "2016-03-07")]
    pit = point_in_time_check(cfg, tables, dates)
    assert pit["passed"].all(), pit


def test_extra_features_are_opt_in_and_idempotent():
    from churnlab.config import DEFAULT_CONFIG, load_config
    from churnlab.models import features as F

    syn = load_config(DEFAULT_CONFIG)
    assert not syn["models"].get("extra_numeric")
    assert not syn["scoring"].get("extra_tables") and not syn["scoring"].get("extra_sql")
    before = (list(F.OTHER_NUMERIC), list(F.NUMERIC), list(F.FEATURES))
    try:
        F.use_extra_features(["auto_renew_on"])
        F.use_extra_features(["auto_renew_on"])
        assert F.NUMERIC.count("auto_renew_on") == 1
        assert F.FEATURES == F.NUMERIC + F.CATEGORICAL
    finally:
        for lst, orig in zip((F.OTHER_NUMERIC, F.NUMERIC, F.FEATURES), before, strict=True):
            lst[:] = orig


def test_auto_renew_off_rule_ranks_auto_renew_off_first():
    import numpy as np

    from churnlab.models.baseline import DEFAULT_VARIANTS, UsageDropRule

    assert "auto_renew_off" not in DEFAULT_VARIANTS
    X = pd.DataFrame(
        {
            "account_id": range(4),
            "auto_renew_on": [1, 0, 1, 0],
            "days_until_renewal": [1, 20, 5, 3],
            "login_days_30": [10] * 4,
        }
    )
    s = UsageDropRule("auto_renew_off").predict_score(X)
    assert np.argsort(-s).tolist() == [3, 1, 0, 2]
