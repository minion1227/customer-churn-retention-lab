# Retention dashboard (Tableau / Power BI)

`churnlab export-dashboards` writes tidy CSV extracts to `dashboards/data/`:

| File | Grain | Use |
|---|---|---|
| `weekly_top_lists.csv` | account x scoring Monday (top 100) | This week's call list with probability and reason codes |
| `model_weekly_metrics.csv` | model x test Monday | Precision@100, recall@100, PR-AUC by week and model |
| `monitoring_weekly.csv` | scoring Monday | Score PSI, most-drifted feature, realized precision@100, status |
| `experiment_weekly.csv` | assignment week x arm | Accounts assigned and churned per cohort (simulated outcomes) |

## Suggested layout (one page each)

1. **This week's list:** table sorted by rank with the reason codes; filters for plan and billing cycle;
   KPI tiles for accounts scored, expected churners in the list (sum of probabilities) and open tickets.
2. **Is the list better than the rule?** Line chart of precision@100 by test Monday, one line per model,
   with the base-rate line; bar of mean hits per 100 calls.
3. **Model health:** PSI by week with 0.10 / 0.25 reference lines, coloured by status; realized
   precision@100 once labels close.
4. **Experiment:** churn rate by arm per cohort week; cumulative difference with a note that the decision
   is made only at the planned readout.

## Publishing
* **Tableau Public** (free): connect to the CSVs, build the sheets, publish, and link the dashboard
  from the README. Data on Tableau Public is public, which is fine here because it is synthetic.
* **Power BI Desktop** (free) for building; publishing to the web needs a Power BI account. Commit
  the `.pbix` to `dashboards/` if you build one.

An interactive Plotly version of the model chart is generated automatically at
`reports/figures/weekly_precision_interactive.html`.
