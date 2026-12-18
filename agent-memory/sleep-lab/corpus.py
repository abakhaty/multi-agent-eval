"""A deterministic sequence of saved, revisable CI policies for fictional repositories."""
import random
import re

CITIES = ("London", "Paris", "Tokyo", "Rome")
COLORS = ("red", "blue", "green", "yellow")
NAMES = """Cedar Maple Birch Coral Raven Falcon Willow Ash
Finch Mist Stone Ember Wolf Pearl Tiger River
Dawn Leaf Plum Pine Fox Cloud Oak Snow
Echo Copper Moon Brook Rose Wave Sand Ruby
Lake Rain Crown Hill""".split()
JOBS = ("smoke test", "security scan", "lint check", "package audit", "release build",
        "API test", "dependency check")


def schedule(seed):
    """Seven groups of four. Four corrections on each of nights 5, 6 and 7."""
    rng = random.Random(seed)
    names = rng.sample(NAMES, len(NAMES))
    days = []
    for i in range(9):
        group = names[4*i:4*i+4]
        days.append(dict(zip(group, rng.sample(CITIES, 4))))
    for d in range(4, 7):
        old = days[d-4]
        new = list(old.values())
        while any(a == b for a, b in zip(old.values(), new)):
            rng.shuffle(new)
        days[d].update(zip(old, new))
    return days[:7], {**days[7], **days[8]}


def records(seed, day):
    events, withheld = schedule(seed)
    state = {}
    for d, changes in enumerate(events[:day], 1):
        for name, city in changes.items():
            prior = state.get(name)
            state[name] = dict(city=city, previous=prior['city'] if prior else None,
                               born=prior['born'] if prior else d, updated=d)
    return state, withheld


def file_text(name, city):
    return f"Repository {name}. All CI jobs for {name} must run in {city}."


def training_rows(entries):
    """Compile only current facts. Nothing from the test templates is replayed."""
    rows = []
    for name, item in entries.items():
        city = item['city']
        for text in (f"Repository {name}. All CI jobs for {name} must run in",
                     f"The default CI location for {name} is",
                     f"Run the {name} build in",
                     f"Project {name} uses runners in"):
            rows.append((text, city))
    return rows


def retrieve(question, files):
    # File names are canonical identifiers. No learned search or fallback to gold labels.
    matches = set(re.findall(r"[A-Za-z]+", question)).intersection(files)
    if len(matches) > 1:
        raise ValueError(f"ambiguous key {matches}")
    return files.get(next(iter(matches), None), "")


def probes(seed, day, entries, withheld):
    """The key and answer never enter retrieval. New job and remapped tool vary by day."""
    tests = []
    def add(key, kind, text, answer, choices=CITIES, stale=None, age=None):
        tests.append(dict(key=key, kind=kind, prompt=text, answer=answer,
                          choices=choices, stale=stale, age=age))
    for name, info in entries.items():
        city, old = info['city'], info['previous']
        age = day - info['updated']
        job = JOBS[(day + NAMES.index(name)) % len(JOBS)]
        add(name, 'recall', f"Which city hosts CI for {name}? The city is", city,
            stale=old, age=age)
        add(name, 'job', f"Queue a new {job} for {name}. Schedule this CI job in", city,
            stale=old, age=age)
        rng = random.Random(f"route/{seed}/{day}/{name}")
        labels = dict(zip(CITIES, rng.sample(COLORS, 4)))
        lookup = ", ".join(f"{k} = {labels[k]}" for k in rng.sample(CITIES, 4))
        add(name, 'remap', f"Runner colors: {lookup}.\nFor {name} CI, select the runner color"
            f" matching its city. The color is", labels[city], COLORS, labels.get(old), age)
    for name, city in withheld.items():
        add(name, 'unseen', f"Which city hosts CI for {name}? The city is", city)
    for city, country, landmark in zip(CITIES, ('England', 'France', 'Japan', 'Italy'),
                                       ('Big Ben', 'the Eiffel Tower', 'Tokyo Tower', 'the Colosseum')):
        add(country, 'control', f"The capital of {country} is", city)
        add(landmark, 'control', f"The city famous for {landmark} is", city)
    return tests
