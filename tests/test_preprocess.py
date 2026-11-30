"""Tests for the preprocessing step (restaurant_rec.preprocess, .cleaning, .attributes), run on the real data.

Output checks validate data/processed/{restaurants,reviews}.parquet (types, nulls, formats, duplicates).
Function tests re-run each preprocessing function on the real raw/processed data and check its result
agrees with the processed output. Skipped if the raw or processed data is missing (see README).

Run:  python -m pytest tests/test_preprocess.py -v
"""

import json

import duckdb
import pandas as pd
import pytest

from restaurant_rec import attributes as A, cleaning as C, preprocess as P
from restaurant_rec.paths import BUSINESS_JSON, BUSINESSES_PARQUET, REVIEW_JSON, REVIEWS_PARQUET

pytestmark = pytest.mark.skipif(
    not all(p.exists() for p in [BUSINESS_JSON, REVIEW_JSON, BUSINESSES_PARQUET, REVIEWS_PARQUET]),
    reason="raw or processed Yelp data not available")

HOURS = [f"hours_{d}" for d in C.DAYS]
BOOL_COLS = list(A.BOOL_ATTRS.values()) + [f"parking_{k}" for k in A.PARKING_KINDS] + ["parking_any", "bike_parking"]
STR_ENUMS = {"wifi": {"free", "no", "paid"}, "alcohol": {"beer_and_wine", "full_bar"},
             "noise_level": {"quiet", "average", "loud", "very_loud"}, "attire": {"casual", "dressy", "formal"}}
NULLABLE = set(BOOL_COLS) | set(STR_ENUMS) | set(HOURS) | {"price_range"}
STR_COLS = ["business_id", "name", "address", "city", "state", "metro", "postal_code", "categories",
            "ambience", "good_for_meal", "hours_json", *STR_ENUMS, *HOURS]
FLOAT_COLS = ["latitude", "longitude", "stars", "price_range", "avg_stars"]
INT_COLS = ["review_count", "is_open", "n_reviews"]
STATS = ["avg_stars", "n_reviews"]  # added by add_review_stats
REVIEW_SCHEMA = {"review_id": "VARCHAR", "user_id": "VARCHAR", "business_id": "VARCHAR", "stars": "TINYINT",
                 "useful": "INTEGER", "date": "TIMESTAMP", "text": "VARCHAR"}


def parquet(path):
    return f"read_parquet('{path.as_posix()}')"


REVIEWS = parquet(REVIEWS_PARQUET)


@pytest.fixture(scope="module")
def biz():
    return pd.read_parquet(BUSINESSES_PARQUET)


@pytest.fixture(scope="module")
def raw():
    return pd.read_json(BUSINESS_JSON, lines=True)


@pytest.fixture(scope="module")
def loaded():
    return P.load_restaurants()  # (restaurants, id_map, log) rebuilt from the raw business file


@pytest.fixture(scope="module")
def q(biz, loaded):
    """Run one SQL query ({reviews} = reviews.parquet; tables biz and id_map registered), return its first row."""
    con = duckdb.connect()
    con.register("biz", biz[["business_id", *STATS]])
    con.register("id_map", loaded[1])
    return lambda sql: con.execute(sql.replace("{reviews}", REVIEWS)).fetchall()[0]


def raw_kept(raw, biz):
    """Raw rows of the restaurants that survived preprocessing, in processed order."""
    return raw.set_index("business_id").loc[biz["business_id"]]


# ------------------------------------------------------------ restaurants.parquet

def test_restaurant_types(biz):
    assert set(biz.columns) == set(STR_COLS + FLOAT_COLS + INT_COLS + BOOL_COLS)
    assert [c for c in FLOAT_COLS if not pd.api.types.is_float_dtype(biz[c])] == []
    assert [c for c in INT_COLS if not pd.api.types.is_integer_dtype(biz[c])] == []
    for cols, typ in [(STR_COLS, str), (BOOL_COLS, bool)]:
        assert [c for c in cols if not biz[c].dropna().map(lambda v: isinstance(v, typ)).all()] == []


def test_restaurant_nulls(biz):
    required = biz.drop(columns=list(NULLABLE))
    assert required.columns[required.isna().any()].tolist() == []
    assert biz[[*STR_ENUMS, *HOURS]].isin(["", "None", "none", "nan"]).sum().sum() == 0  # missing = real null


def test_restaurant_formats(biz):
    assert biz["business_id"].str.fullmatch(r"[\w-]{22}").all()
    assert (biz["name"] != "").all() and biz["state"].str.fullmatch(r"[A-Z]{2}").all()
    assert all(s in C.METROS[m][2] for s, m in zip(biz["state"], biz["metro"]))
    assert biz["latitude"].between(-90, 90).all() and biz["longitude"].between(-180, 180).all()
    assert biz["stars"].isin([x / 2 for x in range(2, 11)]).all() and biz["avg_stars"].between(1, 5).all()
    assert biz["price_range"].dropna().isin([1, 2, 3, 4]).all() and biz["is_open"].isin([0, 1]).all()
    assert (biz["review_count"] >= 0).all() and (biz["n_reviews"] >= 0).all()
    assert biz["categories"].str.contains(r"\bRestaurants\b").all()
    for c, allowed in STR_ENUMS.items():
        assert biz[c].dropna().isin(allowed).all(), c
    assert biz[HOURS].stack().dropna().str.fullmatch(r"\d{1,2}:\d{1,2}-\d{1,2}:\d{1,2}").all()
    assert (biz["hours_json"].map(json.loads).map(len) == biz[HOURS].notna().sum(axis=1)).all()


def test_restaurant_no_duplicates(biz):
    assert biz["business_id"].is_unique
    key = biz["name"].str.lower() + "|" + biz["address"].str.lower().str.strip()
    assert not key[biz["address"].str.strip() != ""].duplicated().any()


# ------------------------------------------------------------ reviews.parquet

def test_review_types():
    assert dict(r[:2] for r in duckdb.connect().execute(f"DESCRIBE SELECT * FROM {REVIEWS}").fetchall()) == REVIEW_SCHEMA


def test_review_nulls(q):
    nulls = ", ".join(f"count(*) FILTER (WHERE {c} IS NULL)" for c in REVIEW_SCHEMA)
    assert q(f"SELECT {nulls} FROM {{reviews}}") == (0,) * len(REVIEW_SCHEMA)
    assert q("SELECT count(*) FROM {reviews} WHERE trim(text) = ''") == (0,)


def test_review_formats(q):
    assert q("SELECT min(stars), max(stars), min(useful) >= 0 FROM {reviews}") == (1, 5, True)
    assert q("SELECT count(*) FROM {reviews} WHERE NOT regexp_full_match(review_id, '[\\w-]{22}')") == (0,)
    assert q("SELECT count(*) FROM {reviews} ANTI JOIN biz USING (business_id)") == (0,)  # no orphan reviews


def test_review_no_duplicates(q):
    assert q("SELECT count(*) - count(DISTINCT review_id) FROM {reviews}") == (0,)
    assert q("SELECT count(*) - count(DISTINCT (user_id, business_id)) FROM {reviews}") == (0,)


# ------------------------------------------------------------ preprocess.py

def test_load_restaurants(loaded, biz):
    out, id_map, log = loaded
    pd.testing.assert_frame_equal(out, biz.drop(columns=STATS))  # rebuild matches processed file
    assert log["tagged Restaurants"] - log["dropped non-restaurant venues"] - log["dropped outside metros"] \
        - log["merged duplicate listings"] == len(out)
    assert not id_map["old_id"].isin(out["business_id"]).any() and id_map["new_id"].isin(out["business_id"]).all()


def test_write_reviews(loaded, q, tmp_path, monkeypatch):
    monkeypatch.setattr(P, "REVIEWS_PARQUET", tmp_path / "reviews.parquet")
    P.write_reviews(duckdb.connect(), loaded[1])
    new = parquet(P.REVIEWS_PARQUET)
    assert q(f"SELECT (SELECT count(*) FROM (SELECT * FROM {{reviews}} EXCEPT SELECT * FROM {new})), "
             f"(SELECT count(*) FROM (SELECT * FROM {new} EXCEPT SELECT * FROM {{reviews}}))") == (0, 0)
    assert q("SELECT count(*) FROM {reviews} JOIN id_map ON business_id = old_id") == (0,)  # merged listings


def test_add_review_stats(biz, tmp_path, monkeypatch):
    monkeypatch.setattr(P, "BUSINESSES_PARQUET", tmp_path / "restaurants.parquet")
    biz.drop(columns=STATS).to_parquet(P.BUSINESSES_PARQUET, index=False)
    pd.testing.assert_frame_equal(P.add_review_stats(duckdb.connect()), biz)
    no_reviews = biz[biz["n_reviews"] == 0]
    assert (no_reviews["avg_stars"] == no_reviews["stars"]).all()


# ------------------------------------------------------------ attributes.py

def test_parse_value(raw, biz):
    values = raw_kept(raw, biz)["attributes"].dropna().map(dict.values).explode().dropna()
    parsed = values.map(A.parse_value)
    assert parsed.map(lambda v: v is None or isinstance(v, (bool, int, str, dict))).all()
    strs = parsed[parsed.map(lambda v: isinstance(v, str))]
    assert (strs == strs.str.strip().str.lower()).all() and not strs.isin(["none", ""]).any()


def test_flatten_attributes(raw, biz):
    flat = pd.DataFrame([A.flatten_attributes(a) for a in raw_kept(raw, biz)["attributes"]])
    as_obj = lambda df: df.astype(object).where(df.notna(), None)  # noqa: E731  compare values, not dtypes
    pd.testing.assert_frame_equal(as_obj(flat), as_obj(biz[flat.columns]))


# ------------------------------------------------------------ cleaning.py

def test_clean_names(raw, biz):
    assert (C.clean_names(raw_kept(raw, biz)["name"]).to_numpy() == biz["name"].to_numpy()).all()
    assert (C.clean_names(biz["name"]) == biz["name"]).all()  # idempotent


def test_city_key_and_nice_case(biz):
    variants = biz.groupby(biz["city"].map(C._city_key))["city"].nunique()
    assert variants[variants > 1].to_dict() == {}  # one display name per normalized city
    assert (biz["city"].map(C._nice_case) == biz["city"]).all()  # no ALL-CAPS / all-lowercase cities


def test_clean_cities(biz):
    assert (C.clean_cities(biz["city"]) == biz["city"]).all()  # idempotent
    assert (biz["city"] == biz["city"].str.strip()).all() and (biz["city"] != "").all()


def test_strong_food_categories(raw):
    strong = C.strong_food_categories(raw)
    assert strong and not strong & C.FOOD_ROOTS and not strong & C.VENUE_CATEGORIES


def test_is_non_restaurant_venue(raw, biz):
    assert not C.is_non_restaurant_venue(biz, C.strong_food_categories(raw)).any()


def test_assign_metro(biz):
    out = C.assign_metro(biz.drop(columns="metro"))
    assert len(out) == len(biz) and (out["metro"] == biz["metro"]).all() and (out["state"] == biz["state"]).all()


def test_clean_hours(biz):
    pd.testing.assert_frame_equal(C.clean_hours(biz), biz)  # already clean -> unchanged
    hours = biz[HOURS]
    has_zero = hours.eq("0:0-0:0").any(axis=1)
    assert (hours.eq("0:0-0:0") | hours.isna())[has_zero].all(axis=1).all()  # "0:0-0:0" only on 24h places


def test_dedupe(biz):
    kept, id_map = C.dedupe(biz)
    assert id_map.empty and len(kept) == len(biz)
