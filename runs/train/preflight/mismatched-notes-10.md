# Preflight gate P1: ten mismatched reader notes (verbatim)

From `cases-val.jsonl` of the preflight run (Qwen/Qwen3-4B-Instruct-2507, base model, adapter off). 480 items, 215 where the note's ruled-out set differs from the simulator's. These are the first ten in file order, not a random sample. Cause indices are as stored in the file.

Match rate by evidence kind (matches / items): eliminator 207/240, hunch 53/120, pair 5/120.

## 1. val-2a-00000 E8 (kind: pair)

Situation: At Stayfinder, weekly checkout conversion fell from 3.9% to 3.1% over the last four weeks.

Causes:
- [0] A list-price increase took effect at the start of the period.
- [1] A site outage made the service unavailable for part of the period.
- [2] A normal seasonal lull explains the change.
- [3] The card processor began declining a larger share of payments.
- [4] Organic search rankings fell after a search-engine update.
- [5] Support response times lengthened, and waiting customers gave up.

Evidence: Domestic cards account for the whole decline; foreign-card volume was unchanged.

Note: The decline is specific to domestic cards, while foreign-card volume remained unchanged, indicating the issue is not a general drop in traffic or a systemic service outage. This suggests the cause is related to domestic card processing or pricing.

Simulator rules_out: []. Note rules out: [1, 4, 5].

## 2. val-2a-00000 E2 (kind: pair)

Situation: At Stayfinder, weekly checkout conversion fell from 3.9% to 3.1% over the last four weeks.

Causes:
- [0] A list-price increase took effect at the start of the period.
- [1] A site outage made the service unavailable for part of the period.
- [2] A normal seasonal lull explains the change.
- [3] The card processor began declining a larger share of payments.
- [4] Organic search rankings fell after a search-engine update.
- [5] Support response times lengthened, and waiting customers gave up.

Evidence: The processor's stricter fraud rules apply only to cards issued outside the country.

Note: The evidence indicates that the card processor's stricter fraud rules affect only cards issued outside the country, which suggests that the decline in checkout conversion is not due to a general increase in declined payments. This rules out H4 as a cause.

Simulator rules_out: []. Note rules out: [3].

## 3. val-2a-00001 E1 (kind: hunch)

Situation: At Brightdesk, seven-day retention of new users dropped from 41% to 33% over the last four weeks.

Causes:
- [0] A measurement change undercounts events that still happen.
- [1] A competitor launched an aggressive discount that drew customers away.
- [2] A normal seasonal lull explains the change.
- [3] A site outage made the service unavailable for part of the period.
- [4] Marketing emails began landing in spam for a major mailbox provider.
- [5] Popular items went out of stock.

Evidence: An analyst remarked that 'this time of year is usually slow'.

Note: The evidence suggests a seasonal lull as a possible explanation for the drop in seven-day retention, supporting H3.

Simulator rules_out: []. Note rules out: [0, 1, 3, 4, 5].

## 4. val-2a-00001 E2 (kind: eliminator)

Situation: At Brightdesk, seven-day retention of new users dropped from 41% to 33% over the last four weeks.

Causes:
- [0] A measurement change undercounts events that still happen.
- [1] A competitor launched an aggressive discount that drew customers away.
- [2] A normal seasonal lull explains the change.
- [3] A site outage made the service unavailable for part of the period.
- [4] Marketing emails began landing in spam for a major mailbox provider.
- [5] Popular items went out of stock.

Evidence: Hourly traffic shows no gaps, and the decline is spread evenly across all days. Inbox-placement monitoring shows 97% inbox delivery at every provider throughout the period.

Note: The evidence shows no site outages or spam issues, and traffic remains consistent, ruling out disruptions to service availability or email delivery. The even spread of the decline across days suggests no sudden event like a competitor's discount or stock issues.

Simulator rules_out: [3, 4]. Note rules out: [1, 3, 4].

## 5. val-2a-00001 E3 (kind: pair)

Situation: At Brightdesk, seven-day retention of new users dropped from 41% to 33% over the last four weeks.

Causes:
- [0] A measurement change undercounts events that still happen.
- [1] A competitor launched an aggressive discount that drew customers away.
- [2] A normal seasonal lull explains the change.
- [3] A site outage made the service unavailable for part of the period.
- [4] Marketing emails began landing in spam for a major mailbox provider.
- [5] Popular items went out of stock.

Evidence: A seasonal dip of this kind appears in past years only in the southern market.

Note: The evidence indicates that a seasonal lull is specific to the southern market, suggesting that the drop in retention is not a general seasonal trend but localized. This supports H3 as a plausible cause and rules out broader seasonal patterns.

Simulator rules_out: []. Note rules out: [2].

## 6. val-2a-00001 E5 (kind: eliminator)

Situation: At Brightdesk, seven-day retention of new users dropped from 41% to 33% over the last four weeks.

Causes:
- [0] A measurement change undercounts events that still happen.
- [1] A competitor launched an aggressive discount that drew customers away.
- [2] A normal seasonal lull explains the change.
- [3] A site outage made the service unavailable for part of the period.
- [4] Marketing emails began landing in spam for a major mailbox provider.
- [5] Popular items went out of stock.

Evidence: Finance's independent count from billing records shows the same decline. Out-of-stock page views were at their usual low level.

Note: The decline in seven-day retention is confirmed by independent billing records, and out-of-stock page views remain low, indicating that stock shortages are not a factor. This supports a general drop in user retention that is consistent across data sources.

Simulator rules_out: [0, 5]. Note rules out: [3, 5].

## 7. val-2a-00001 E6 (kind: pair)

Situation: At Brightdesk, seven-day retention of new users dropped from 41% to 33% over the last four weeks.

Causes:
- [0] A measurement change undercounts events that still happen.
- [1] A competitor launched an aggressive discount that drew customers away.
- [2] A normal seasonal lull explains the change.
- [3] A site outage made the service unavailable for part of the period.
- [4] Marketing emails began landing in spam for a major mailbox provider.
- [5] Popular items went out of stock.

Evidence: The southern market is the one place the metric held steady.

Note: The steady retention in the southern market suggests that the drop in retention is not due to a broad external factor like a competitor's discount or a site outage affecting all regions, but rather something specific to other markets. This indicates the change is not due to a universal issue like a measurement error or a widespread spam problem.

Simulator rules_out: []. Note rules out: [0, 1, 3, 4].

## 8. val-2a-00001 E7 (kind: hunch)

Situation: At Brightdesk, seven-day retention of new users dropped from 41% to 33% over the last four weeks.

Causes:
- [0] A measurement change undercounts events that still happen.
- [1] A competitor launched an aggressive discount that drew customers away.
- [2] A normal seasonal lull explains the change.
- [3] A site outage made the service unavailable for part of the period.
- [4] Marketing emails began landing in spam for a major mailbox provider.
- [5] Popular items went out of stock.

Evidence: Someone posted in chat that the site 'seemed down for a minute'.

Note: The evidence of a user reporting the site 'seemed down for a minute' suggests a possible temporary service disruption, which is consistent with a site outage.

Simulator rules_out: []. Note rules out: [0, 1, 2, 4, 5].

## 9. val-2a-00002 E8 (kind: hunch)

Situation: At Lumen Learning, weekly checkout conversion fell from 3.9% to 3.1% over the last four weeks.

Causes:
- [0] A mobile app release introduced a defect on the main purchase screen.
- [1] Support response times lengthened, and waiting customers gave up.
- [2] Paid advertising spend was cut, reducing qualified traffic.
- [3] Organic search rankings fell after a search-engine update.
- [4] A measurement change undercounts events that still happen.
- [5] A competitor launched an aggressive discount that drew customers away.

Evidence: A sales rep noted two prospects 'were also looking at' a rival product.

Note: The evidence that two prospects were looking at a rival product suggests external competition may have influenced customer behavior, supporting H6. This does not directly address conversion rates or internal changes like app defects, support times, or measurement issues.

Simulator rules_out: []. Note rules out: [0, 1, 2, 3, 4].

## 10. val-2a-00002 E2 (kind: eliminator)

Situation: At Lumen Learning, weekly checkout conversion fell from 3.9% to 3.1% over the last four weeks.

Causes:
- [0] A mobile app release introduced a defect on the main purchase screen.
- [1] Support response times lengthened, and waiting customers gave up.
- [2] Paid advertising spend was cut, reducing qualified traffic.
- [3] Organic search rankings fell after a search-engine update.
- [4] A measurement change undercounts events that still happen.
- [5] A competitor launched an aggressive discount that drew customers away.

Evidence: Organic search sessions were level with the prior period. Finance's independent count from billing records shows the same decline.

Note: The evidence shows that organic search traffic and billing records both show no change in volume, indicating that a drop in traffic (as in H3 or H4) is not the cause. The decline in checkout conversion is consistent across independent data sources, ruling out measurement error (H5) as a primary cause.

Simulator rules_out: [3, 4]. Note rules out: [2, 3, 4].
