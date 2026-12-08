# Retention experiment protocol

## Assignment
Each Monday the top 200 at-risk accounts that were never assigned before are split by a salted hash:
100 treatment, 100 control. Assignment is permanent. Check the arm with the API
(`GET /experiment/assignment/{account_id}`) before any proactive contact.

## Logging
Log every outreach attempt and whether the customer engaged (reached = yes/no). Do not skip hard or
unpleasant accounts in the treatment group: the analysis compares assigned groups, including people who
ignored the outreach.

## Never contact control accounts proactively
Answer their tickets as usual, but no proactive outreach until the experiment reads out.
