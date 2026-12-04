"""Scaling tests: latency of every function in recommender.py on the real data vs a 10x copy.

The 10x copy stacks the processed Yelp data 10 times (517k rows) to check that latency grows
about linearly with data size and that requests stay responsive at larger volume.
Skipped if data/processed/ has not been built (see README). Takes about a minute.

Run (with the timing table):  python -m pytest tests/test_scaling.py -s
"""

import statistics
import time

import joblib
import pandas as pd
import pytest

import restaurant_rec.recommender as R
from restaurant_rec.paths import BUSINESSES_PARQUET, TEXT_INDEX
from restaurant_rec.recommender import Preferences, Recommender

pytestmark = pytest.mark.skipif(not BUSINESSES_PARQUET.exists() or not TEXT_INDEX.exists(),
                                reason="processed Yelp data not built")

SCALE = 10
DAY, MINUTES = "Friday", 19 * 60
PHILLY = (39.95, -75.16)


def median_time(fn, repeats):
    """Median wall time of fn() over `repeats` runs, after one warm-up run."""
    fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def requests(biz):
    """Typical: a narrow Philadelphia search. Everything: every restaurant, all features on."""
    liked = list(biz[biz["metro"] == "Philadelphia, PA"].nlargest(3, "n_reviews")["business_id"])
    typical = Preferences(state="PA", metro="Philadelphia, PA", min_price=1, max_price=2,
                          required=["takeout"], min_reviews=10, open_day=DAY, open_minutes=MINUTES,
                          location=PHILLY, radius_km=15, query="spicy ramen", liked_ids=liked)
    everything = Preferences(include_closed=True, open_day=DAY, open_minutes=MINUTES,
                             location=PHILLY, query="spicy ramen", liked_ids=liked)
    group = [Preferences(state="PA", metro="Philadelphia, PA", query=q, max_price=mp)
             for q, mp in [("ramen", 2), ("pizza", 3), ("vegan brunch", 4)]]
    return typical, everything, group


def benchmark(rec, raw, index, typical, everything, group, repeats):
    """Median latency (seconds) of each recommender.py function on one dataset."""
    df = rec.biz
    cand_t, cand_e = rec.filter(typical), rec.filter(everything)
    row = df.iloc[0]
    return {
        "_parse_span (1 call)": median_time(lambda: R._parse_span("11:0-21:30"), 1000),
        "is_open_at (1 row)": median_time(lambda: R.is_open_at(row, DAY, MINUTES), 200),
        "is_open_at (all rows, loop)": median_time(
            lambda: df.apply(lambda r: R.is_open_at(r, DAY, MINUTES), axis=1), 1),
        "is_open_mask (all rows)": median_time(lambda: R.is_open_mask(df, DAY, MINUTES), repeats),
        "haversine_km (all rows)": median_time(
            lambda: R.haversine_km(*PHILLY, df["latitude"], df["longitude"]), repeats),
        "active_weights": median_time(lambda: R.active_weights(typical), 1000),
        "__init__": median_time(lambda: Recommender(raw, index), repeats),
        "filter (typical)": median_time(lambda: rec.filter(typical), repeats),
        "filter (everything)": median_time(lambda: rec.filter(everything), repeats),
        "text_similarity (typical)": median_time(lambda: rec.text_similarity(cand_t, typical), repeats),
        "text_similarity (everything)": median_time(lambda: rec.text_similarity(cand_e, everything), repeats),
        "score (typical)": median_time(lambda: rec.score(cand_t, typical), repeats),
        "score (everything)": median_time(lambda: rec.score(cand_e, everything), repeats),
        "recommend (typical, k=50)": median_time(lambda: rec.recommend(typical, 50), repeats),
        "recommend (everything, k=50)": median_time(lambda: rec.recommend(everything, 50), repeats),
        "recommend_group (3 people)": median_time(lambda: rec.recommend_group(group, 10), repeats),
    }


def fmt(seconds):
    return f"{seconds * 1e6:8.1f}us" if seconds < 1e-3 else f"{seconds * 1000:8.1f}ms"


@pytest.fixture(scope="module")
def setup():
    index = joblib.load(TEXT_INDEX)
    real = Recommender(pd.read_parquet(BUSINESSES_PARQUET), index)
    raw = real.biz.drop(columns="bayes_rating")
    big_raw = pd.concat([raw] * SCALE, ignore_index=True)
    big = Recommender(big_raw, index)
    return {"real": (real, raw), f"{SCALE}x": (big, big_raw), "index": index,
            "requests": requests(raw)}


@pytest.fixture(scope="module")
def timings(setup):
    typical, everything, group = setup["requests"]
    out = {}
    for label, repeats in [("real", 5), (f"{SCALE}x", 3)]:
        rec, raw = setup[label]
        out[label] = benchmark(rec, raw, setup["index"], typical, everything, group, repeats)
    return out


def test_scaling_report(timings):
    """Print the latency table (visible with -s)."""
    big = f"{SCALE}x"
    print(f"\n{'function':32} {'real':>11} {big:>11} {'ratio':>7}")
    for name, t_real in timings["real"].items():
        t_big = timings[big][name]
        print(f"{name:32} {fmt(t_real):>11} {fmt(t_big):>11} {t_big / t_real:6.1f}x")
    assert timings["real"].keys() == timings[big].keys()


def test_scaling_roughly_linear(timings):
    """Functions that work on the whole dataset grow about linearly: 10x data -> well under 20x time."""
    for name, t_real in timings["real"].items():
        if "all rows" in name or name.split(" ")[0] in ("filter", "text_similarity", "score",
                                                       "recommend", "recommend_group", "__init__"):
            ratio = timings[f"{SCALE}x"][name] / t_real
            assert ratio < 2 * SCALE, f"{name} grew {ratio:.1f}x for {SCALE}x data"


def test_per_row_helpers_constant(timings):
    """Per-call helpers don't depend on data size (allow generous noise on microsecond timings)."""
    for name in ("_parse_span (1 call)", "is_open_at (1 row)", "active_weights"):
        assert timings[f"{SCALE}x"][name] < 5 * timings["real"][name] + 1e-5


def test_responsive_at_scale(timings):
    """NFR-2: a typical request is under 2 s at both sizes; the worst case is under 2 s on real data."""
    assert timings["real"]["recommend (typical, k=50)"] < 2.0
    assert timings[f"{SCALE}x"]["recommend (typical, k=50)"] < 2.0
    assert timings["real"]["recommend (everything, k=50)"] < 2.0


def test_open_mask_matches_loop_and_is_faster(setup, timings):
    """The vectorized open-hours filter gives the loop's exact answer and is faster at 10x."""
    big, _ = setup[f"{SCALE}x"]
    loop = big.biz.apply(lambda r: R.is_open_at(r, DAY, MINUTES), axis=1).astype(bool)
    assert (loop == R.is_open_mask(big.biz, DAY, MINUTES)).all()
    t = timings[f"{SCALE}x"]
    assert t["is_open_mask (all rows)"] < t["is_open_at (all rows, loop)"]
