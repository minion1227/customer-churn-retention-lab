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
