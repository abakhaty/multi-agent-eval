"""Text bank for procedurally generated cases. No model writes these, so cases cost
nothing to generate and wording cannot depend on which cause is true.

Each cause type has: a statement of the cause, two independent refutations, a pair of
facts that refute it only together, and one suggestive observation. The suggestive
observation is the same text whether or not the cause is true.

Revised 2026-12-01 after the first GPU preflight. A check with a stronger reader (Claude
Haiku 5.5) showed that some refutations only weakened their cause and that pair halves
of the form "the decline is only in segment X" argued against other causes by
themselves. Refutations now deny the event outright. A pair is a rule ("whenever the
event happens, field K changes") and a reading ("field K did not change"), with a counter
code drawn per case, so neither half means anything alone and the code cannot be
memorised.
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

PAIR_READING = "The reference field {code} kept the same value throughout the period."


def new_code(rng) -> str:
    """A counter code with no meaning, drawn per case."""
    return f"{rng.choice('BCDFGHJKLMNPQRSTVWXZ')}-{rng.randrange(10, 100)}"


def pair_halves(cause_type: str, code: str) -> tuple[str, str]:
    """The rule and the reading that refute a cause only together."""
    entry = CAUSES[cause_type]
    return entry[3].format(code=code), entry[4].format(code=code)


# name: (cause, refutation 1, refutation 2, pair rule, pair reading, suggestion)
CAUSES = {
    "price": (
        "A list-price increase took effect at the start of the period.",
        "Pricing configuration history shows no list-price change to any plan in the last six months.",
        "Finance confirms every invoice in the period used the same price table as the quarter before.",
        "Whenever a list-price increase takes effect, the reference field {code} changes its value.",
        PAIR_READING,
        "Two customers wrote to support saying the product felt expensive lately.",
    ),
    "release": (
        "A mobile app release introduced a defect on the main purchase screen.",
        "The release log shows no mobile deployments during or in the month before the period.",
        "The app stores show the same mobile app version live since three months before the period.",
        "Whenever a mobile app release goes out, the reference field {code} changes its value.",
        PAIR_READING,
        "An engineer mentioned in standup that the purchase screen 'felt sluggish' on a test phone.",
    ),
    "payments": (
        "The card processor began declining a larger share of payments.",
        "Processor reports show the card approval rate unchanged at 94% before and during the period.",
        "Payment-declined events per thousand attempts were level across the last eight weeks.",
        "Whenever the card processor's decline rate rises, the reference field {code} changes its value.",
        PAIR_READING,
        "A support agent recalled 'a few' callers whose cards did not go through.",
    ),
    "ads": (
        "Paid advertising spend was cut, reducing qualified traffic.",
        "Ad platform billing shows spend within 1% of the prior period, with no paused campaigns.",
        "Paid traffic sessions and their share of all sessions were unchanged.",
        "Whenever paid advertising spend is cut, the reference field {code} changes its value.",
        PAIR_READING,
        "The marketing lead said in a weekly note that budgets 'feel tight' this quarter.",
    ),
    "competitor": (
        "A competitor launched an aggressive discount that drew customers away.",
        "The competitor's discount, by its own announcement, began two weeks after the period ended.",
        "The competitor's pricing page and its public archive show no discount or promotion at any point in the period.",
        "Whenever a competitor launches a discount, the reference field {code} changes its value.",
        PAIR_READING,
        "A sales rep noted two prospects 'were also looking at' a rival product.",
    ),
    "seo": (
        "Organic search rankings fell after a search-engine update.",
        "Rank tracking shows the same positions for all tracked terms on every day of the period.",
        "The search engine's own console reports no change in average position during the period.",
        "Whenever organic search rankings fall, the reference field {code} changes its value.",
        PAIR_READING,
        "A contractor commented that 'search has been weird lately'.",
    ),
    "email": (
        "Marketing emails began landing in spam.",
        "Inbox-placement monitoring shows 97% inbox delivery at every provider throughout the period.",
        "Email open rates were unchanged for each mailbox provider.",
        "Whenever marketing emails land in spam, the reference field {code} changes its value.",
        PAIR_READING,
        "One subscriber replied that a newsletter 'went to junk'.",
    ),
    "onboarding": (
        "A redesigned onboarding flow confused new users.",
        "The onboarding flow has had no design or copy changes since last year.",
        "Version history of the onboarding screens shows the same build live for the last fourteen months.",
        "Whenever the onboarding flow is redesigned, the reference field {code} changes its value.",
        PAIR_READING,
        "A new user tweeted that getting started 'took a while'.",
    ),
    "stock": (
        "Popular items went out of stock.",
        "Inventory reports show every top-200 item in stock on every day of the period.",
        "The stock system logged zero out-of-stock events for any item during the period.",
        "Whenever a popular item goes out of stock, the reference field {code} changes its value.",
        PAIR_READING,
        "A warehouse note mentions 'tight supply' on some lines.",
    ),
    "outage": (
        "A site outage made the service unavailable for part of the period.",
        "Uptime monitoring recorded 99.99% availability with no incidents in the period.",
        "The incident log and the status page show no outage or degraded service on any day of the period.",
        "Whenever the site is unavailable, even briefly, the reference field {code} changes its value.",
        PAIR_READING,
        "Someone posted in chat that the site 'seemed down for a minute'.",
    ),
    "shipping": (
        "Shipping fees were raised at checkout.",
        "Checkout configuration shows shipping fees unchanged for over a year.",
        "Average shipping charged per order was identical to the prior period.",
        "Whenever shipping fees are raised, the reference field {code} changes its value.",
        PAIR_READING,
        "A reviewer wrote that delivery 'isn't cheap'.",
    ),
    "seasonal": (
        "A normal seasonal lull explains the change.",
        "In each of the last three years the affected metric rose slightly across these same weeks, with no dip.",
        "The same weeks last year showed no dip at all; the decline is just as large when measured against them.",
        "Whenever a seasonal lull begins, the reference field {code} changes its value.",
        PAIR_READING,
        "An analyst remarked that 'this time of year is usually slow'.",
    ),
    "tracking": (
        "A measurement change undercounts events that still happen.",
        "The analytics pipeline had no schema, tag or definition changes in the last quarter.",
        "Finance's independent count from billing records shows the same decline.",
        "Whenever a measurement definition changes, the reference field {code} changes its value.",
        PAIR_READING,
        "A dashboard owner said some numbers 'looked off' last month.",
    ),
    "support": (
        "Support response times lengthened, and waiting customers gave up.",
        "Every support ticket in the period got its first response within the same 15-minute target as before.",
        "The support queue report shows no backlog and no change in response times on any day of the period.",
        "Whenever support response times lengthen, the reference field {code} changes its value.",
        PAIR_READING,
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
