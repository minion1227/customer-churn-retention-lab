"""Synthetic subscription-software world. ALL DATA PRODUCED HERE IS SIMULATED.

The generator simulates at *daily* grain and the pipeline scores *weekly*, so that
"login days in the last 7 days" is a real computation over dated events rather than a
pre-aggregated column.

Mechanics (documented in docs/data_dictionary.md):

* Each account has a latent engagement state that follows an AR(1) process around an
  account-specific mean. "Champion leaves" shocks permanently lower that mean, poor
  onboarding depresses engagement in the first weeks, and pending cancellations disengage.
* Daily active users ~ Binomial(seats, sigmoid(engagement + weekday + season)). The
  education segment has a summer dip in *usage* that does NOT raise churn risk: a trap
  for a pure usage-drop rule.
* Support tickets arrive at a rate that rises when engagement is low and for new
  accounts; each has created/resolved timestamps, a category and free text.
* Renewals are charged on the billing anniversary. Failed charges enter dunning
  (retries on day +3, +7, +12); if every retry fails the subscription ends
  (involuntary churn).
* Voluntary cancellation is a daily hazard driven by low engagement, open tickets,
  recent payment failures, early tenure, plan and a one-off price increase, plus an
  unexplainable "budget" component. A cancellation takes effect at the end of the paid
  period (paid-through date), which is the churn date used for labels.
* The primary churn driver is stored in a ground-truth table (``truth_churn``) used only
  by the experiment simulator, never by the model.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta

import numpy as np
import pandas as pd

from churnlab.config import Config

PLANS = np.array(["basic", "pro", "business"])
PLAN_PRICE = np.array([49.0, 149.0, 499.0])
PLAN_HAZARD = np.array([0.20, 0.0, -0.40])
PLAN_MU = np.array([-0.15, 0.10, 0.30])
INDUSTRIES = np.array(["software", "retail", "education", "healthcare", "finance", "agency"])
INDUSTRY_P = np.array([0.28, 0.18, 0.12, 0.12, 0.12, 0.18])
CHANNELS = np.array(["self_serve", "sales", "partner"])
REGIONS = np.array(["NA", "EU", "APAC", "LATAM"])
REGION_P = np.array([0.45, 0.30, 0.15, 0.10])
TICKET_CATS = np.array(["how_to", "setup", "bug", "billing", "feature_request"])
DRIVERS = ["low_engagement", "support_friction", "onboarding", "price"]

REASON_TEXT = {
    "low_engagement": ["not using it enough", "team stopped using the product", "no longer needed"],
    "support_friction": ["poor support experience", "too many bugs", "issues never resolved"],
    "onboarding": ["too hard to set up", "could not get the team onboarded", "too complex"],
    "price": ["too expensive", "price increase", "found a cheaper tool"],
    "budget": [
        "budget cuts",
        "company closed",
        "switched to competitor",
        "merged with another company",
    ],
    "involuntary": ["payment failed", "card expired"],
}

INTEGRATIONS = ["Slack", "Salesforce", "HubSpot", "Google Drive", "Zapier", "Jira", "SSO"]
SUBJECTS = {
    "how_to": ["How do I {x}?", "Question about {x}", "Need help with {x}"],
    "setup": ["Setting up the {i} integration", "Can't connect {i}", "Inviting my team"],
    "bug": [
        "Dashboard not loading",
        "Export fails with an error",
        "Sync with {i} is broken",
        "App is very slow since the update",
    ],
    "billing": [
        "Question about my invoice",
        "Card was declined",
        "Charged twice this month",
        "How do I update payment details?",
    ],
    "feature_request": ["Feature request: {x}", "Would love support for {x}", "Missing {x}"],
}
TOPICS = [
    "build a report",
    "share a dashboard",
    "set user permissions",
    "schedule exports",
    "create automations",
    "use the API",
    "bulk import data",
    "custom fields",
]
FRUSTRATION = [
    "This is the second time I am asking about this.",
    "Still waiting on a fix.",
    "Honestly this is getting frustrating.",
    "Nobody on my team can figure this out.",
]
INTENT = [
    "We are evaluating other tools right now.",
    "Not sure this is the right fit for us anymore.",
    "If this can't be fixed we may need to cancel.",
    "Our team has mostly stopped using it.",
]
POSITIVE = ["Thanks in advance!", "Love the product otherwise.", "Appreciate the quick help."]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _ticket_text(
    rng: np.random.Generator, cat: str, frustrated: bool, intent: bool
) -> tuple[str, str]:
    subj = rng.choice(SUBJECTS[cat]).format(x=rng.choice(TOPICS), i=rng.choice(INTEGRATIONS))
    body = [f"Hi, {subj[0].lower() + subj[1:]}"]
    if cat == "setup":
        body.append(
            f"We are trying to connect {rng.choice(INTEGRATIONS)} and the steps in the docs don't match what we see."
        )
    elif cat == "bug":
        body.append("Several people on the team are affected and it blocks our weekly reporting.")
    elif cat == "billing":
        body.append("Please check the latest charge on our account.")
    elif cat == "how_to":
        body.append(f"I could not find how to {rng.choice(TOPICS)} in the help center.")
    else:
        body.append("This would make the product much more useful for our workflow.")
    if frustrated:
        body.append(str(rng.choice(FRUSTRATION)))
    if intent:
        body.append(str(rng.choice(INTENT)))
    if not frustrated and not intent and rng.random() < 0.5:
        body.append(str(rng.choice(POSITIVE)))
    return subj, " ".join(body)


def generate(
    cfg: Config,
    n_initial: int | None = None,
    daily_signups: float | None = None,
    seed: int | None = None,
) -> dict[str, pd.DataFrame]:
    sc = cfg["synthetic"]
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    start = date.fromisoformat(sc["start_date"])
    end = cfg.calendar.data_end
    n_days = (end - start).days + 1
    n0 = int(n_initial if n_initial is not None else sc["n_initial_accounts"])
    lam = float(daily_signups if daily_signups is not None else sc["daily_signups"])
    price_day = (date.fromisoformat(sc["price_increase_date"]) - start).days
    incident_days = set(
        rng.choice(
            n_days, size=int(sc["incident_days_per_year"] * n_days / 365), replace=False
        ).tolist()
    )

    # ---------------- accounts ----------------
    new_counts = rng.poisson(lam, n_days)
    n = n0 + int(new_counts.sum())
    signup = np.concatenate([-rng.integers(1, 1100, n0), np.repeat(np.arange(n_days), new_counts)])
    plan = rng.choice(3, n, p=[0.55, 0.35, 0.10])
    channel = np.where(
        plan == 0, rng.choice(3, n, p=[0.80, 0.08, 0.12]), rng.choice(3, n, p=[0.35, 0.45, 0.20])
    )
    annual = rng.random(n) < np.where(plan == 2, 0.45, np.where(plan == 1, 0.22, 0.10))
    period = np.where(annual, 365, 30)
    seat_mu = np.array([1.0, 2.0, 3.3])[plan]
    seats = np.clip(np.round(rng.lognormal(seat_mu, 0.5)), 1, 150).astype(int)
    industry = rng.choice(len(INDUSTRIES), n, p=INDUSTRY_P)
    region = rng.choice(len(REGIONS), n, p=REGION_P)
    poor_onb = rng.random(n) < 0.25
    card_risk = rng.random(n) < 0.15
    mu = rng.normal(0, 0.55, n) + PLAN_MU[plan] + 0.10 * (channel == 1) - 0.35 * poor_onb
    e = mu + rng.normal(0, 0.3, n)
    e_slow = e.copy()  # ~30-day moving average of engagement

    status = np.full(n, -1, dtype=np.int8)  # -1 not yet, 1 active, 2 pending cancel, 0 ended
    status[signup <= 0] = 1
    end_day = np.full(n, -1, dtype=np.int64)
    cancel_day = np.full(n, -1, dtype=np.int64)
    cancel_hour = np.zeros(n)
    churn_type = np.full(n, "", dtype=object)
    driver = np.full(n, "", dtype=object)
    shock_count = np.zeros(n, dtype=np.int16)
    open_tickets = np.zeros(n, dtype=np.int32)
    resolve_sched: dict[int, list[int]] = defaultdict(list)
    last_fail = np.full(n, -10_000, dtype=np.int64)
    dunning_end = np.full(n, -1, dtype=np.int64)  # day dunning gives up (-1 = not in dunning)
    retry_days: dict[int, list[tuple[int, int]]] = defaultdict(list)  # day -> [(acct, renewal_day)]

    # plan history rows
    ph_rows: list[tuple] = [(i, int(signup[i]), int(plan[i]), int(seats[i])) for i in range(n)]
    # billing periods: current period for initial accounts
    bp_acct, bp_start, bp_end, bp_amt = [], [], [], []

    def add_period(i, start_day, end_day_, amount):
        bp_acct.append(i)
        bp_start.append(start_day)
        bp_end.append(end_day_)
        bp_amt.append(amount)

    for i in np.where(signup <= 0)[0]:
        k = (0 - signup[i]) // period[i]
        ps = signup[i] + k * period[i]
        add_period(i, ps, ps + period[i], PLAN_PRICE[plan[i]] * (12 * 0.85 if annual[i] else 1))

    pay_rows: list[tuple] = []
    act_acct, act_day, act_users, act_sess, act_min = [], [], [], [], []
    tk_rows: list[tuple] = []

    days_of_week = [(start + timedelta(days=d)).weekday() for d in range(n_days)]
    for d in range(n_days):
        cur = start + timedelta(days=d)
        # new signups become active; first billing period paid at signup
        newly = np.where(signup == d)[0]
        if len(newly):
            status[newly] = 1
            for i in newly:
                amt = PLAN_PRICE[plan[i]] * (12 * 0.85 if annual[i] else 1)
                add_period(i, d, d + period[i], amt)
                pay_rows.append((i, d, rng.random() * 24, amt, "succeeded", None))
        # tickets resolved today
        for i in resolve_sched.pop(d, []):
            open_tickets[i] -= 1

        alive = np.where(status >= 1)[0]
        if len(alive) == 0:
            continue
        tenure = d - signup[alive]

        # ---- latent engagement ----
        shock = rng.random(len(alive)) < 0.0011
        if shock.any():
            mu[alive[shock]] -= rng.uniform(0.8, 1.5, shock.sum())
            shock_count[alive[shock]] += 1
        recover = rng.random(len(alive)) < 0.0006
        if recover.any():
            mu[alive[recover]] = np.minimum(mu[alive[recover]] + 0.6, 1.2)
        e[alive] = mu[alive] + 0.97 * (e[alive] - mu[alive]) + rng.normal(0, 0.12, len(alive))
        e_slow[alive] = 0.967 * e_slow[alive] + 0.033 * e[alive]
        ramp = np.where(poor_onb[alive], 1.3, 0.4) * np.exp(-np.maximum(tenure, 0) / 25.0)
        z = e[alive] - ramp  # "true" engagement (drives risk)
        pend = status[alive] == 2
        season = np.zeros(len(alive))
        if (cur.month == 12 and cur.day >= 22) or (cur.month == 1 and cur.day <= 2):
            season -= 0.6
        is_summer = (cur.month in (7, 8)) or (cur.month == 6 and cur.day >= 15)
        if is_summer:
            season -= 1.0 * (industry[alive] == 2)  # education summer break
        wd = -1.4 if days_of_week[d] >= 5 else 0.0
        z_usage = z + season - 1.2 * pend

        # ---- activity ----
        p_user = _sigmoid(-0.2 + 1.3 * z_usage + wd)
        users = rng.binomial(seats[alive], p_user)
        m = users > 0
        if m.any():
            idx = alive[m]
            u = users[m]
            act_acct.append(idx)
            act_day.append(np.full(len(idx), d, dtype=np.int32))
            act_users.append(u.astype(np.int32))
            act_sess.append((u + rng.poisson(0.6 * u)).astype(np.int32))
            act_min.append(
                np.round(u * rng.gamma(2.0, 11.0 * np.exp(0.25 * z_usage[m]))).astype(np.int32)
            )

        # ---- voluntary-cancellation hazard (computed before tickets so text can reflect it) ----
        recent_fail = (d - last_fail[alive]) <= 30
        c_eng = 1.2 * np.maximum(-z, 0)
        c_drop = 2.0 * np.maximum(e_slow[alive] - e[alive], 0)  # recent decline in engagement
        # attribution only: split the engagement term into a slow-onboarding part (ramp) and the rest
        attr_eng = 1.2 * np.maximum(-e[alive], 0) + c_drop
        attr_onb_ramp = 1.2 * ramp
        c_fric = 0.45 * np.minimum(open_tickets[alive], 4) + 0.6 * recent_fail
        c_onb = 0.6 * (tenure < 90) * poor_onb[alive] + 0.25 * (tenure < 90)
        price_shock = (plan[alive] == 0) & (d >= price_day) & (d < price_day + 75)
        c_price = 0.9 * price_shock
        lin = (
            c_eng
            + c_drop
            + c_fric
            + c_onb
            + c_price
            - 0.25 * np.log1p(np.maximum(tenure, 0) / 365.0)
            + PLAN_HAZARD[plan[alive]]
        )
        days_to_renew = period[alive] - ((d - signup[alive]) % period[alive])
        renew_mult = np.where(annual[alive], np.where(days_to_renew <= 45, 6.0, 0.12), 1.0)
        h_struct = 0.00030 * np.exp(lin) * renew_mult
        h_budget = 0.00012 * renew_mult
        h = h_struct + h_budget

        # ---- support tickets ----
        rate = 0.0025 * (1 + np.log1p(seats[alive])) * np.exp(
            -0.45 * np.clip(z, -3, 3)
        ) + 0.012 * np.exp(-np.maximum(tenure, 0) / 20.0) * (1 + poor_onb[alive])
        rate = rate * np.where(pend, 0.4, 1.0)
        if d in incident_days:
            rate = rate * 3.0
        n_new = rng.poisson(rate)
        for j in np.where(n_new > 0)[0]:
            i = alive[j]
            for _ in range(n_new[j]):
                probs = np.array([0.30, 0.15, 0.30, 0.10, 0.15])
                if tenure[j] < 60:
                    probs[1] += 0.35
                if recent_fail[j]:
                    probs[3] += 0.6
                if d in incident_days:
                    probs[2] += 0.8
                if z[j] < -0.8:
                    probs[0] += 0.25
                cat = TICKET_CATS[rng.choice(5, p=probs / probs.sum())]
                frustrated = open_tickets[i] >= 1 and rng.random() < 0.6
                intent = rng.random() < min(0.35, h[j] * 60)
                prio = (
                    "high"
                    if (cat == "bug" and rng.random() < 0.5) or frustrated
                    else ("normal" if rng.random() < 0.8 else "low")
                )
                dur = (
                    rng.lognormal(np.log(1.2), 0.8)
                    if rng.random() > 0.12
                    else rng.lognormal(np.log(12), 0.6)
                )
                if cat == "bug" and d in incident_days:
                    dur += 4
                created = d + rng.random()
                resolved = created + dur
                subj, body = _ticket_text(rng, cat, frustrated, intent)
                csat = int(
                    np.clip(
                        np.round(
                            4.3
                            - 0.25 * dur
                            - 1.0 * frustrated
                            - 0.8 * (z[j] < -1)
                            + rng.normal(0, 0.6)
                        ),
                        1,
                        5,
                    )
                )
                tk_rows.append((i, created, resolved, cat, prio, subj, body, csat))
                open_tickets[i] += 1
                resolve_sched[int(np.ceil(resolved))].append(i)

        # ---- voluntary cancellation decisions (active accounts not in dunning) ----
        can = (status[alive] == 1) & (dunning_end[alive] < 0)
        decide = can & (rng.random(len(alive)) < h)
        for j in np.where(decide)[0]:
            i = alive[j]
            status[i] = 2
            cancel_day[i] = d
            cancel_hour[i] = rng.random() * 24
            churn_type[i] = "voluntary"
            end_day[i] = d + int(days_to_renew[j])
            if rng.random() < h_budget[j] / h[j]:
                driver[i] = "budget"
            else:
                contrib = np.array(
                    [attr_eng[j], c_fric[j], c_onb[j] + attr_onb_ramp[j], c_price[j]]
                )
                driver[i] = DRIVERS[int(np.argmax(contrib))] if contrib.max() > 0.05 else "budget"

        # ---- renewals, payments, dunning ----
        renew_today = alive[((d - signup[alive]) % period[alive] == 0) & (d > signup[alive])]
        for i in renew_today:
            if status[i] == 2:  # pending cancellation reaches paid-through date
                status[i] = 0
                end_day[i] = d
                continue
            amt = PLAN_PRICE[plan[i]] * (12 * 0.85 if annual[i] else 1)
            p_fail = 0.03 + 0.10 * card_risk[i]
            if rng.random() < p_fail:
                code = rng.choice(["card_declined", "expired_card", "insufficient_funds"])
                pay_rows.append((i, d, rng.random() * 24, amt, "failed", code))
                last_fail[i] = d
                dunning_end[i] = d + 12
                for r in (3, 7, 12):
                    retry_days[d + r].append((i, d))
            else:
                pay_rows.append((i, d, rng.random() * 24, amt, "succeeded", None))
                add_period(i, d, d + period[i], amt)
        for i, renewal_day in retry_days.pop(d, []):
            if dunning_end[i] < 0 or status[i] == 0:
                continue
            amt = PLAN_PRICE[plan[i]] * (12 * 0.85 if annual[i] else 1)
            if rng.random() < 0.5:
                pay_rows.append((i, d, rng.random() * 24, amt, "succeeded", None))
                add_period(i, d, renewal_day + period[i], amt)
                dunning_end[i] = -1
            else:
                pay_rows.append(
                    (
                        i,
                        d,
                        rng.random() * 24,
                        amt,
                        "failed",
                        rng.choice(["card_declined", "expired_card", "insufficient_funds"]),
                    )
                )
                last_fail[i] = d
                if d >= dunning_end[i]:
                    status[i] = 0
                    end_day[i] = d
                    churn_type[i] = "involuntary"
                    driver[i] = "involuntary"
                    dunning_end[i] = -1

        # ---- occasional plan changes (point-in-time plan joins must respect these) ----
        act = alive[status[alive] == 1]
        up = act[(rng.random(len(act)) < 0.0004) & (e[act] > 0.6) & (plan[act] < 2)]
        down = act[(rng.random(len(act)) < 0.0003) & (e[act] < -0.6) & (plan[act] > 0)]
        for i in up:
            plan[i] += 1
            ph_rows.append((i, d, int(plan[i]), int(seats[i])))
        for i in down:
            plan[i] -= 1
            ph_rows.append((i, d, int(plan[i]), int(seats[i])))

        # pending accounts whose end_day is today (annual renewals handled above)
        ending = alive[(status[alive] == 2) & (end_day[alive] <= d)]
        status[ending] = 0

    # ---------------- assemble tables ----------------
    def to_date(day_idx):
        return pd.to_datetime(start) + pd.to_timedelta(np.asarray(day_idx), unit="D")

    def to_ts(day_float):
        return pd.to_datetime(start) + pd.to_timedelta(
            np.round(np.asarray(day_float) * 86400), unit="s"
        )

    ids = np.arange(n)
    sizes = np.where(seats <= 10, "1-10", np.where(seats <= 50, "11-50", "51+"))
    accounts = pd.DataFrame(
        {
            "account_id": ids,
            "signup_date": to_date(signup),
            "billing_cycle": np.where(annual, "annual", "monthly"),
            "industry": INDUSTRIES[industry],
            "company_size": sizes,
            "acquisition_channel": CHANNELS[channel],
            "region": REGIONS[region],
        }
    )

    ph = pd.DataFrame(ph_rows, columns=["account_id", "day", "plan_idx", "seats"])
    ph = ph.sort_values(["account_id", "day"], kind="stable")
    ph["effective_from"] = to_date(ph["day"])
    ph["effective_to"] = ph.groupby("account_id")["effective_from"].shift(-1)
    ph["plan"] = PLANS[ph["plan_idx"]]
    ph["mrr"] = PLAN_PRICE[ph["plan_idx"]]
    plan_history = ph[
        ["account_id", "plan", "mrr", "seats", "effective_from", "effective_to"]
    ].reset_index(drop=True)

    ended = end_day >= 0
    final_end = np.where(ended & (end_day <= n_days - 1), end_day, -1)
    reason, reason_at = [], []
    for i in ids:
        if final_end[i] >= 0:
            reason.append(rng.choice(REASON_TEXT[driver[i] or "budget"]))
            reason_at.append(final_end[i])
        else:
            reason.append(None)
            reason_at.append(np.nan)
    has_cancel = cancel_day >= 0
    subscriptions = pd.DataFrame(
        {
            "account_id": ids,
            "start_date": to_date(signup),
            "cancel_requested_at": pd.Series(
                to_ts(np.where(has_cancel, cancel_day + cancel_hour / 24, 0))
            ).where(has_cancel),
            "end_date": pd.Series(to_date(np.where(final_end >= 0, final_end, 0))).where(
                final_end >= 0
            ),
            "churn_type": pd.Series(churn_type).where(final_end >= 0),
            # Entered by the CS team when the account closes: NOT available at scoring time.
            "cancellation_reason": reason,
            "reason_recorded_at": pd.Series(
                to_date(np.nan_to_num(np.array(reason_at), nan=0).astype(int))
            ).where(final_end >= 0),
        }
    )

    billing_periods = (
        pd.DataFrame(
            {
                "account_id": bp_acct,
                "period_start": to_date(bp_start),
                "period_end": to_date(bp_end),
                "amount": np.round(bp_amt, 2),
            }
        )
        .sort_values(["account_id", "period_start"])
        .reset_index(drop=True)
    )

    pay = pd.DataFrame(
        pay_rows, columns=["account_id", "day", "hour", "amount", "status", "failure_code"]
    )
    payments = pd.DataFrame(
        {
            "payment_id": np.arange(len(pay)),
            "account_id": pay["account_id"],
            "attempted_at": to_ts(pay["day"] + pay["hour"] / 24),
            "amount": np.round(pay["amount"], 2),
            "status": pay["status"],
            "failure_code": pay["failure_code"],
        }
    )

    activity_daily = pd.DataFrame(
        {
            "account_id": np.concatenate(act_acct),
            "activity_date": to_date(np.concatenate(act_day)),
            "active_users": np.concatenate(act_users),
            "sessions": np.concatenate(act_sess),
            "usage_minutes": np.concatenate(act_min),
        }
    )

    tk = pd.DataFrame(
        tk_rows,
        columns=[
            "account_id",
            "created",
            "resolved",
            "category",
            "priority",
            "subject",
            "body",
            "csat_score",
        ],
    )
    resolved_in_data = tk["resolved"] <= n_days
    tickets = pd.DataFrame(
        {
            "ticket_id": np.arange(len(tk)),
            "account_id": tk["account_id"],
            "created_at": to_ts(tk["created"]),
            "resolved_at": pd.Series(to_ts(tk["resolved"])).where(resolved_in_data),
            "category": tk["category"],
            "priority": tk["priority"],
            "subject": tk["subject"],
            "body": tk["body"],
            # Survey sent after resolution: a post-outcome field (leakage trap if used naively).
            "csat_score": tk["csat_score"].where(resolved_in_data),
        }
    )

    truth = pd.DataFrame(
        {
            "account_id": ids,
            "churn_driver": pd.Series(driver).replace("", None),
            "poor_onboarding": poor_onb,
            "card_risk": card_risk,
            "champion_shocks": shock_count,
        }
    )
    return {
        "accounts": accounts,
        "plan_history": plan_history,
        "subscriptions": subscriptions,
        "billing_periods": billing_periods,
        "payments": payments,
        "activity_daily": activity_daily,
        "tickets": tickets,
        "truth_churn": truth,
    }


def write_tables(tables: dict[str, pd.DataFrame], out_dir) -> None:
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(out / f"{name}.parquet", index=False)
