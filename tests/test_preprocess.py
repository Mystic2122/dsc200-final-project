"""Behavior tests for the preprocessing step (restaurant_rec.preprocess, .cleaning, .attributes).

Every test uses small hand-made inputs covering edge cases (malformed values, nulls, formatting
variants, duplicates), so no Yelp data is needed. The pipeline tests run load_restaurants ->
write_reviews -> add_review_stats on a synthetic Yelp dump and validate the output schema.

Run:  python -m pytest tests/test_preprocess.py -v
"""

import json

import duckdb
import numpy as np
import pandas as pd
import pytest

from restaurant_rec import attributes as A, cleaning as C, preprocess as P

HOURS = [f"hours_{d}" for d in C.DAYS]
BOOL_COLS = list(A.BOOL_ATTRS.values()) + [f"parking_{k}" for k in A.PARKING_KINDS] + ["parking_any", "bike_parking"]
STR_ENUMS = {"wifi": {"free", "no", "paid"}, "alcohol": {"beer_and_wine", "full_bar"},
             "noise_level": {"quiet", "average", "loud", "very_loud"}, "attire": {"casual", "dressy", "formal"}}
NULLABLE = set(BOOL_COLS) | set(STR_ENUMS) | set(HOURS) | {"price_range"}
STR_COLS = ["business_id", "name", "address", "city", "state", "metro", "postal_code", "categories",
            "ambience", "good_for_meal", "hours_json", *STR_ENUMS, *HOURS]
FLOAT_COLS = ["latitude", "longitude", "stars", "price_range", "avg_stars"]
INT_COLS = ["review_count", "is_open", "n_reviews"]
REVIEW_SCHEMA = {"review_id": "VARCHAR", "user_id": "VARCHAR", "business_id": "VARCHAR", "stars": "TINYINT",
                 "useful": "INTEGER", "date": "TIMESTAMP", "text": "VARCHAR"}


# ------------------------------------------------------------ synthetic Yelp dump

def bid(short):  # Yelp ids are 22 chars
    return short.ljust(22, "x")


def _biz(b, name, cats="Restaurants, Pizza", lat=39.95, lon=-75.16, city="Philadelphia", state="PA",
         address="1 Main St", is_open=1, review_count=10, stars=3.5, attrs=None, hours=None, postal="19107"):
    return dict(business_id=bid(b), name=name, address=address, city=city, state=state, postal_code=postal,
                latitude=lat, longitude=lon, stars=stars, review_count=review_count, is_open=is_open,
                attributes=attrs, categories=cats, hours=hours)


def _rev(rid, user, b, stars=4, useful=1, date="2020-01-01 00:00:00"):
    return dict(review_id=rid, user_id=user, business_id=bid(b), stars=float(stars), useful=useful,
                funny=0, cool=0, text=f"text {rid}", date=date)


BUSINESSES = [
    _biz("keep", " Joe's  Pizza ", review_count=100, stars=4.5, hours={"Monday": "0:0-0:0", "Tuesday": "11:0-21:0"},
         attrs={"RestaurantsPriceRange2": "2", "WiFi": "u'free'", "Alcohol": "u'none'", "HasTV": "True",
                "BusinessParking": "{'lot': True"}),                                   # malformed dict
    _biz("dupe", "JOE'S PIZZA", address="1 main st ", is_open=0, review_count=300),     # duplicate listing
    _biz("hotel", "Grand Hotel", cats="Restaurants, Hotels"),                         # venue
    _biz("far", "Nowhere Diner", lat=0.0, lon=0.0),                                   # outside every metro
    _biz("nogeo", "Lost Diner", lat=None, lon=None),                                  # missing coordinates
    _biz("shoe", "Shoe Store", cats="Shopping"),                                      # not a restaurant
    _biz("nocat", "Mystery", cats=None),                                              # null categories
    _biz("edm", "Poutine Place", lat=53.54, lon=-113.50, city="EDMONTON", state="XMS", postal="T5J 0N3",
         hours={d: "0:0-0:0" for d in C.DAYS}),                                       # 24h, bad state
    _biz("taco1", "Taco Cart", lat=27.95, lon=-82.46, city="tampa, fl", state="FL", address=""),
    _biz("taco2", "Taco Cart", lat=27.96, lon=-82.47, city="Tampa", state="FL", address=""),  # no address
]
REVIEWS = [
    _rev("r1", "u1", "keep", 5), _rev("r2", "u1", "keep", 3, date="2021-01-01 00:00:00"),  # repeat -> latest
    _rev("r3", "u2", "dupe", 2, useful=-4),                                              # moved to keep
    _rev("r3b", "u2", "keep", 4, date="2019-01-01 00:00:00"),                            # older than r3
    _rev("r4", "u3", "hotel"), _rev("r5", "u3", "shoe"), _rev("r8", "u3", "ghost"),       # dropped
    _rev("r6", "u4", "edm", 1),
    _rev("r7b", "u5", "taco1", 1), _rev("r7a", "u5", "taco1", 5),                         # same date -> by id
]


def write_jsonl(path, rows):
    path.write_text("\n".join(map(json.dumps, rows)))


def run_pipeline(tmp, businesses, reviews=()):
    write_jsonl(tmp / "business.json", businesses)
    write_jsonl(tmp / "review.json", reviews)
    with pytest.MonkeyPatch.context() as mp:
        for attr, file in [("BUSINESS_JSON", "business.json"), ("REVIEW_JSON", "review.json"),
                           ("BUSINESSES_PARQUET", "restaurants.parquet"), ("REVIEWS_PARQUET", "reviews.parquet")]:
            mp.setattr(P, attr, tmp / file)
        biz, id_map, log = P.load_restaurants()
        if not reviews:
            return dict(biz=biz)
        biz.to_parquet(P.BUSINESSES_PARQUET, index=False)
        con = duckdb.connect()
        P.write_reviews(con, id_map)
        final = P.add_review_stats(con)
    return dict(biz=biz, id_map=id_map, log=log, final=final, reviews_path=tmp / "reviews.parquet",
                reviews=pd.read_parquet(tmp / "reviews.parquet").set_index("review_id"))


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    return run_pipeline(tmp_path_factory.mktemp("yelp"), BUSINESSES, REVIEWS)


# ------------------------------------------------------------ preprocess.py

def test_load_restaurants_filters_and_logs(pipeline):
    assert list(pipeline["biz"]["business_id"]) == [bid("keep"), bid("edm"), bid("taco1"), bid("taco2")]
    assert pipeline["log"] == {"tagged Restaurants": 8, "dropped non-restaurant venues": 1,
                               "dropped outside metros": 2, "merged duplicate listings": 1}
    assert pipeline["id_map"].to_dict("records") == [{"old_id": bid("dupe"), "new_id": bid("keep")}]


def test_load_restaurants_cleans_values(pipeline):
    joe, edm, taco1, taco2 = (row for _, row in pipeline["biz"].iterrows())
    assert joe["name"] == "Joe's Pizza" and joe["price_range"] == 2 and joe["wifi"] == "free"
    assert joe["has_tv"] is True and joe["takeout"] is None and pd.isna(joe["alcohol"])
    assert joe["parking_lot"] is None and joe["parking_any"] is None          # malformed parking dict
    assert pd.isna(joe["hours_Monday"]) and json.loads(joe["hours_json"]) == {"Tuesday": "11:0-21:0"}
    assert edm["state"] == "AB" and edm["metro"] == "Edmonton, AB" and edm["city"] == "Edmonton"
    assert (edm[HOURS] == "0:0-0:0").all() and edm["postal_code"] == "T5J 0N3"
    assert edm["price_range"] is None or np.isnan(edm["price_range"])         # null attributes
    assert taco1["city"] == taco2["city"] == "Tampa" and taco1["hours_json"] == "{}"


def test_load_restaurants_types_with_numeric_looking_values(tmp_path):
    """Whole-star ratings and all-digit postal codes must not change column types."""
    biz = run_pipeline(tmp_path, [_biz("a", "A", stars=4.0, postal="19107"),
                                  _biz("b", "B", address="2 St", stars=3.0, postal="08002")])["biz"]
    assert pd.api.types.is_float_dtype(biz["stars"])
    assert list(biz["postal_code"]) == ["19107", "08002"]


def test_write_reviews(pipeline):
    r = pipeline["reviews"]
    assert sorted(r.index) == ["r2", "r3", "r6", "r7a"]
    assert r.loc["r3", "business_id"] == bid("keep") and r.loc["r3", "useful"] == 0   # merged + clipped


def test_add_review_stats(pipeline):
    final = pipeline["final"].set_index("business_id")
    assert final.loc[[bid(b) for b in ["keep", "edm", "taco1", "taco2"]], ["avg_stars", "n_reviews"]].values.tolist() \
        == [[2.5, 2], [1.0, 1], [5.0, 1], [3.5, 0]]                                  # no reviews -> Yelp stars


def test_output_schema_nulls_formats_duplicates(pipeline):
    biz = pipeline["final"]
    # types
    assert set(biz.columns) == set(STR_COLS + FLOAT_COLS + INT_COLS + BOOL_COLS)
    assert [c for c in FLOAT_COLS if not pd.api.types.is_float_dtype(biz[c])] == []
    assert [c for c in INT_COLS if not pd.api.types.is_integer_dtype(biz[c])] == []
    for cols, typ in [(STR_COLS, str), (BOOL_COLS, bool)]:
        assert [c for c in cols if not biz[c].dropna().map(lambda v: isinstance(v, typ)).all()] == []
    # nulls: only attributes/hours may be missing, and missing is a real null
    assert biz.drop(columns=list(NULLABLE)).notna().all().all()
    assert not biz[[*STR_ENUMS, *HOURS]].isin(["", "None", "none"]).any().any()
    # formats
    assert biz["state"].str.fullmatch(r"[A-Z]{2}").all() and (biz["name"] == C.clean_names(biz["name"])).all()
    assert all(s in C.METROS[m][2] for s, m in zip(biz["state"], biz["metro"]))
    assert biz[HOURS].stack().dropna().str.fullmatch(r"\d{1,2}:\d{1,2}-\d{1,2}:\d{1,2}").all()
    # duplicates
    assert biz["business_id"].is_unique
    con, src = duckdb.connect(), f"read_parquet('{pipeline['reviews_path'].as_posix()}')"
    assert dict(r[:2] for r in con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall()) == REVIEW_SCHEMA
    assert con.execute(f"SELECT count(*) - count(DISTINCT review_id), count(*) - count(DISTINCT (user_id, business_id))"
                       f" FROM {src}").fetchall() == [(0, 0)]


# ------------------------------------------------------------ attributes.py

@pytest.mark.parametrize("raw, expected", [
    (None, None), ("None", None), ("u'none'", None), ("''", None), ("u' '", None), ("", None),
    ("True", True), ("False", False), ("2", 2), (3, 3), (True, True),
    ("u'Free'", "free"), (" 'FULL_BAR ' ", "full_bar"), ("{'lot': True}", {"lot": True}),
    ("free", "free"),                     # unquoted string -> kept as-is
    ("{'lot': True", "{'lot': True"),     # malformed literal -> kept as-is (callers then ignore it)
])
def test_parse_value(raw, expected):
    assert A.parse_value(raw) == expected


def test_flatten_attributes_missing():
    empty = A.flatten_attributes(None)
    assert empty == A.flatten_attributes({})
    assert all(v is None for k, v in empty.items() if k not in ("ambience", "good_for_meal"))
    assert empty["ambience"] == empty["good_for_meal"] == ""


@pytest.mark.parametrize("attrs, expected", [
    ({"RestaurantsPriceRange2": "None"}, {"price_range": None}),
    ({"RestaurantsPriceRange2": 3}, {"price_range": 3}),
    ({"RestaurantsPriceRange2": "True"}, {"price_range": None}),
    ({"RestaurantsPriceRange2": "5"}, {"price_range": None}),            # out of Yelp's 1-4 range
    ({"GoodForKids": "u'yes'", "HasTV": "None"}, {"good_for_kids": None, "has_tv": None}),
    ({"WiFi": "True", "NoiseLevel": "u'LOUD'"}, {"wifi": None, "noise_level": "loud"}),
    ({"BusinessParking": "{'lot': False}"}, {"parking_lot": False, "parking_any": False, "parking_valet": None}),
    ({"BusinessParking": "{'lot': None, 'street': True}"}, {"parking_lot": None, "parking_any": True}),
    ({"BusinessParking": "None"}, {"parking_any": None}),
    ({"BusinessParking": "{}"}, {"parking_any": None}),
    ({"Ambience": "{'casual': True, 'divey': None, 'fancy': True}"}, {"ambience": "casual"}),
    ({"Ambience": "{'casual': True"}, {"ambience": ""}),
    ({"GoodForMeal": "{'dinner': True, 'lunch': True}"}, {"good_for_meal": "lunch, dinner"}),
])
def test_flatten_attributes(attrs, expected):
    row = A.flatten_attributes(attrs)
    assert {k: row[k] for k in expected} == expected


# ------------------------------------------------------------ cleaning.py

def test_clean_names():
    out = C.clean_names(pd.Series(["  Joe's \t Pizza ", "A\nB", "Café Roma", "", None]))
    assert out[:4].tolist() == ["Joe's Pizza", "A B", "Café Roma", ""] and pd.isna(out[4])


@pytest.mark.parametrize("raw, key", [
    ("Tampa, FL", "tampa"), ("tampa,fl", "tampa"), ("Reno,", "reno"), ("Largo (Walsingham)", "largo"),
    ("Clearwater/ Countryside", "clearwater"), ("St.Louis", "st louis"), ("Saint Louis", "st louis"),
    ("Mt. Laurel Township", "mount laurel"), ("Cherry Hill Twp", "cherry hill"), ("PHILA", "philadelphia"),
    (" Land O'Lakes ,", "land o lakes"), ("  New   Orleans ", "new orleans"), ("", ""),
])
def test_city_key(raw, key):
    assert C._city_key(raw) == key


@pytest.mark.parametrize("raw, nice", [("RENO", "Reno"), ("reno", "Reno"), ("McKinney", "McKinney"),
                                       ("o'fallon", "O'Fallon"), ("", ""), ("123", "123")])
def test_nice_case(raw, nice):
    assert C._nice_case(raw) == nice


def test_clean_cities():
    raw = pd.Series(["Philadelphia", "PHILA", "philly ", "St.Louis", "saint louis", "Land O' Lakes",
                     "Land O' Lakes", "LAND O LAKES", "RENO", "Reno,", None], index=range(10, 21))
    out = C.clean_cities(raw)
    assert out.index.equals(raw.index)
    assert out.tolist() == ["Philadelphia"] * 3 + ["St. Louis"] * 2 + ["Land O' Lakes"] * 3 + ["Reno"] * 2 + [""]


def test_strong_food_categories():
    all_biz = pd.DataFrame({"categories": ["Restaurants, Sushi Bars"] * 20       # 100% food, n=20 -> strong
                            + ["Restaurants, Poke"] * 19                          # n=19 -> too rare
                            + ["Restaurants, Cafes"] * 18 + ["Cafes"] * 2         # exactly 90% -> strong
                            + ["Restaurants, Hotels"] * 2 + ["Hotels"] * 20 + [None, ""]})
    assert C.strong_food_categories(all_biz) == {"Sushi Bars", "Cafes"}


def test_is_non_restaurant_venue():
    cases = [  # (name, categories, is venue)
        ("Grand Hotel", "Restaurants, Hotels", True),                     # venue name
        ("GRAND HOTEL", "Restaurants, Hotels", True),                     # case-insensitive
        ("Hotel Grill", "Restaurants, Hotels", True),                     # venue name beats food name
        ("Museum Cafe", "Restaurants, Museums, Sushi Bars, Ramen", True),  # venue name beats strong cats
        ("Joe's", "Restaurants, Hotels", True),                           # < 2 strong food categories
        ("Joe's", "Restaurants, Hotels, Casinos, Golf, Sushi Bars, Ramen", True),  # >= 3 venue categories
        ("Joe's", "Restaurants, Pizza", False),                           # no venue category
        ("Sushi Spot", "Restaurants, Hotels, Sushi Bars, Ramen", False),  # 2 strong food categories
        ("The Restaurant", "Restaurants, Hotels", False),                 # food name
        ("Joe's", "Restaurants, Hotels & Travel, Hotels, Casinos, Sushi Bars, Ramen", False),  # H&T not counted
    ]
    biz = pd.DataFrame(cases, columns=["name", "categories", "venue"])
    assert C.is_non_restaurant_venue(biz, {"Sushi Bars", "Ramen"}).tolist() == biz["venue"].tolist()


def test_assign_metro():
    biz = pd.DataFrame({"latitude": [39.95, 39.93, 27.99 + 0.70, 27.99 + 0.75, 0.0, np.nan],
                        "longitude": [-75.16, -75.12, -82.48, -82.48, 0.0, np.nan],
                        "state": ["XMS", "NJ", "FL", "FL", "PA", "PA"]}, index=list("abcdef"))
    before = biz.copy()
    out = C.assign_metro(biz)
    assert out.index.tolist() == ["a", "b", "c"]                        # > 80 km or no coordinates -> dropped
    assert out[["metro", "state"]].values.tolist() == [["Philadelphia, PA", "PA"],   # typo state fixed
                                                       ["Philadelphia, PA", "NJ"],   # valid metro state kept
                                                       ["Tampa, FL", "FL"]]
    pd.testing.assert_frame_equal(biz, before)                          # input not mutated


def test_clean_hours():
    rows = [["0:0-0:0", "9:0-17:0"] + [None] * 5,    # zero next to real hours -> closed
            ["0:0-0:0"] * 7,                          # every day zero -> open 24h
            ["0:0-0:0"] + [None] * 6,                 # only listed day is zero -> open 24h
            [None] * 7]                               # no hours at all
    biz = pd.DataFrame(rows, columns=HOURS).assign(name=list("abcd"))
    before = biz.copy()
    out = C.clean_hours(biz)
    assert pd.isna(out.loc[0, "hours_Monday"]) and out.loc[0, "hours_Tuesday"] == "9:0-17:0"
    assert (out.loc[1, HOURS] == "0:0-0:0").all() and out.loc[2, "hours_Monday"] == "0:0-0:0"
    assert out.loc[3, HOURS].isna().all() and out["name"].tolist() == list("abcd")
    pd.testing.assert_frame_equal(biz, before)


def test_dedupe():
    biz = pd.DataFrame({
        "business_id": list("abcdefgh"),
        "name":    ["X", "x", "X", "Y", "Y", "Z", "Z", "Z"],
        "address": ["1 St", "1 st ", "2 St", "", None, "5 Ave", "5 ave", "5 AVE"],
        "is_open": [0, 1, 1, 1, 1, 1, 1, 0],
        "review_count": [99, 1, 5, 5, 5, 10, 50, 500],
    })
    kept, id_map = C.dedupe(biz)
    assert kept["business_id"].tolist() == list("bcdeg")                # open beats more reviews
    assert id_map.to_dict("records") == [{"old_id": "a", "new_id": "b"}, {"old_id": "f", "new_id": "g"},
                                         {"old_id": "h", "new_id": "g"}]  # blank/missing address never merged


def test_dedupe_no_duplicates():
    biz = pd.DataFrame({"business_id": ["a", "b"], "name": ["X", "Y"], "address": ["1 St", "1 St"],
                        "is_open": [1, 1], "review_count": [1, 1]})
    kept, id_map = C.dedupe(biz)
    pd.testing.assert_frame_equal(kept, biz)
    assert id_map.empty
