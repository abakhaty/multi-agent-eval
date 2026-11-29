"""Text bank for procedurally generated cases. No model writes these, so cases cost
nothing to generate and wording cannot depend on which cause is true.

Each cause type has: a statement of the cause, two independent refutations, a pair of
facts that refute it only together, and one suggestive observation. The suggestive
observation is the same text whether or not the cause is true.
"""

COMPANIES = [
    "Northwind Grocer", "Lumen Learning", "Harbor Bank", "Tallyworks", "Voltmart",
    "Carelink", "Dishdash", "Stayfinder", "Tunebridge", "Oakframe", "Routely", "Paywise",
    "Fernhill Outfitters", "Brightdesk", "Kestrel Air", "Mapleleaf Pharmacy",
]
METRICS = [
    ("weekly checkout conversion", "fell from 3.9% to 3.1%"),
    ("new-account signups", "dropped about 20%"),
    ("paid renewals", "fell about 15%"),
    ("email click-through rate", "fell from 3.4% to 2.2%"),
    ("average order value", "fell about 12%"),
    ("seven-day retention of new users", "dropped from 41% to 33%"),
]

# name: (cause, refutation 1, refutation 2, pair half 1, pair half 2, suggestion)
CAUSES = {
    "price": (
        "A list-price increase took effect at the start of the period.",
        "Pricing configuration history shows no list-price change to any plan in the last six months.",
        "Finance confirms every invoice in the period used the same price table as the quarter before.",
        "The only pricing change this year was applied to the enterprise tier.",
        "The entire decline is among self-serve customers, who cannot buy the enterprise tier.",
        "Two customers wrote to support saying the product felt expensive lately.",
    ),
    "release": (
        "A mobile app release introduced a defect on the main purchase screen.",
        "The release log shows no mobile deployments during or in the month before the period.",
        "Crash and error rates on the purchase screen were flat week over week on every app version.",
        "The latest mobile release went only to Android devices.",
        "The decline is the same size on iOS, Android and web.",
        "An engineer mentioned in standup that the purchase screen 'felt sluggish' on a test phone.",
    ),
    "payments": (
        "The card processor began declining a larger share of payments.",
        "Processor reports show the card approval rate unchanged at 94% before and during the period.",
        "Payment-declined events per thousand attempts were level across the last eight weeks.",
        "The processor's stricter fraud rules apply only to cards issued outside the country.",
        "Domestic cards account for the whole decline; foreign-card volume was unchanged.",
        "A support agent recalled 'a few' callers whose cards did not go through.",
    ),
    "ads": (
        "Paid advertising spend was cut, reducing qualified traffic.",
        "Ad platform billing shows spend within 1% of the prior period, with no paused campaigns.",
        "Paid traffic sessions and their share of all sessions were unchanged.",
        "The marketing budget cut applied only to the display channel.",
        "Display accounts for under 1% of sessions, and its sessions converted as before.",
        "The marketing lead said in a weekly note that budgets 'feel tight' this quarter.",
    ),
    "competitor": (
        "A competitor launched an aggressive discount that drew customers away.",
        "The competitor's discount, by its own announcement, began two weeks after the period ended.",
        "Exit surveys in the period show no increase in customers naming a rival.",
        "The competitor's discount is offered only in the northern region.",
        "The decline is uniform across regions, including those where the rival does not operate.",
        "A sales rep noted two prospects 'were also looking at' a rival product.",
    ),
    "seo": (
        "Organic search rankings fell after a search-engine update.",
        "Rank tracking shows the same positions for all tracked terms on every day of the period.",
        "Organic search sessions were level with the prior period.",
        "The ranking change affected only the blog subdomain.",
        "Blog visitors make up under 1% of purchasers, and that share did not move.",
        "A contractor commented that 'search has been weird lately'.",
    ),
    "email": (
        "Marketing emails began landing in spam for a major mailbox provider.",
        "Inbox-placement monitoring shows 97% inbox delivery at every provider throughout the period.",
        "Email open rates were unchanged for each mailbox provider.",
        "The spam-folder problem was confined to one small mailbox provider.",
        "Customers on that provider behaved the same as before; the decline is entirely among others.",
        "One subscriber replied that a newsletter 'went to junk'.",
    ),
    "onboarding": (
        "A redesigned onboarding flow confused new users.",
        "The onboarding flow has had no design or copy changes since last year.",
        "Completion rate of each onboarding step matched the prior period.",
        "The redesigned onboarding was shown only to accounts created through partners.",
        "Partner-created accounts performed as before; the decline is among direct signups.",
        "A new user tweeted that getting started 'took a while'.",
    ),
    "stock": (
        "Popular items went out of stock.",
        "Inventory reports show every top-200 item in stock on every day of the period.",
        "Out-of-stock page views were at their usual low level.",
        "The stock-outs were limited to the seasonal category.",
        "Seasonal items are under 2% of orders, and orders excluding them fell just as much.",
        "A warehouse note mentions 'tight supply' on some lines.",
    ),
    "outage": (
        "A site outage made the service unavailable for part of the period.",
        "Uptime monitoring recorded 99.99% availability with no incidents in the period.",
        "Hourly traffic shows no gaps, and the decline is spread evenly across all days.",
        "The only outage in the period lasted forty minutes on a Sunday night.",
        "Excluding that Sunday entirely, the decline is the same size.",
        "Someone posted in chat that the site 'seemed down for a minute'.",
    ),
    "shipping": (
        "Shipping fees were raised at checkout.",
        "Checkout configuration shows shipping fees unchanged for over a year.",
        "Average shipping charged per order was identical to the prior period.",
        "The shipping fee increase applied only to oversize items.",
        "Orders without oversize items fell by the same amount.",
        "A reviewer wrote that delivery 'isn't cheap'.",
    ),
    "seasonal": (
        "A normal seasonal lull explains the change.",
        "In each of the last three years the metric rose slightly across these same weeks.",
        "The year-over-year comparison for the period shows the same decline.",
        "A seasonal dip of this kind appears in past years only in the southern market.",
        "The southern market is the one place the metric held steady.",
        "An analyst remarked that 'this time of year is usually slow'.",
    ),
    "tracking": (
        "A measurement change undercounts events that still happen.",
        "The analytics pipeline had no schema, tag or definition changes in the last quarter.",
        "Finance's independent count from billing records shows the same decline.",
        "The tracking tag was changed only on the help-centre pages.",
        "The metric is computed from server-side order records, which do not use that tag.",
        "A dashboard owner said some numbers 'looked off' last month.",
    ),
    "support": (
        "Support response times lengthened, and waiting customers gave up.",
        "Median first-response time was 11 minutes both before and during the period.",
        "The share of customers who contacted support before leaving was unchanged.",
        "Slower support responses affected only the phone channel.",
        "Phone handles under 3% of contacts, and customers who never contacted support declined equally.",
        "A customer complained in a review about 'waiting ages' for a reply.",
    ),
}
# Cause types that never appear in training cases.
HELD_OUT = ("seasonal", "tracking", "support", "shipping")
NEUTRAL = [
    "The team's weekly sync was moved from Monday to Tuesday.",
    "Two analysts were on leave for part of the period.",
    "The dashboard colour scheme was updated; no figures changed.",
    "A routine dependency upgrade passed all checks.",
    "The quarterly planning document was circulated for comment.",
    "Office hours for the data team were extended by an hour.",
]
