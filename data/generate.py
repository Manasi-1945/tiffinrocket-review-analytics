"""Makes your own review data: data/reviews.csv.

    python data/generate.py --me your.email@example.com

About 1,500 customer reviews for TiffinRocket (a made-up food delivery app) over four weeks. Only about 600 have a
theme and sentiment filled in: the rest are blank, like real life. The labels were made by a busy intern, so a few
may be wrong. The same email always gives the same data (we regenerate it to check your work), and every student's
data is a little different. Please don't edit the file: if you label more reviews, keep them in a file of your own.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import random
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
THEMES = ["late_delivery", "cold_food", "wrong_item", "rude_staff", "price", "app_issue", "other"]
PROBLEMS = THEMES[:-1]
SENTIMENTS = ["positive", "negative", "neutral"]
FIELDS = ["review_id", "date", "text", "theme", "sentiment"]

DISHES = ["biryani", "paneer tikka", "butter chicken", "dal makhani", "veg thali", "pizza", "burger", "momos",
          "masala dosa", "chole bhature", "fries", "hakka noodles", "shawarma", "paneer roll", "pav bhaji"]

# (theme, sentiment) -> what customers write. {n} minutes, {d} {d2} dishes, {p} rupees.
PHRASES = {
    ("late_delivery", "negative"): [
        "order came {n} minutes late", "waited {n} mins for my food", "delivery took forever",
        "said 30 min, came after {n}", "kitna late aaya yaar, {n} min", "rider was roaming around the whole city",
        "still waiting... ordered at 8, got it at 9:40", "deliver hone mein bahut time laga",
        "tracking showed nearby for 40 mins", "{d} reached after {n} minutes", "so late that i ate maggi instead",
        "delivery time keeps increasing, {n} min today", "order was delayed again", "2 hours for a {d}??",
        "late late late", "abhi tak nahi aaya, {n} min ho gaye", "the delay was ridiculous",
        "rider stopped for chai on the way i think, {n} min", "estimated 25 min, actual {n} min",
    ],
    ("late_delivery", "sarcasm"): [
        "great, only {n} minutes late", "wow super fast delivery... just {n} mins", "thanks for delivering my lunch at dinner time",
        "amazing speed, my {d} took {n} minutes", "love waiting {n} min for food, very relaxing",
    ],
    ("late_delivery", "neutral"): [
        "came 10 min late, not a big deal", "a little late but ok", "thoda late tha but chalega",
        "delivery was slower than usual", "bit delayed today",
    ],
    ("cold_food", "negative"): [
        "food was cold", "{d} was ice cold", "everything thanda tha", "{d} arrived cold and soggy",
        "had to microwave everything", "fries were cold and limp", "khana bilkul thanda tha", "dal was lukewarm",
        "not even warm", "cold {d}, cold {d2}, cold everything", "the {d} was stone cold",
        "food reached cold even though the shop is 2 km away", "garam khana chahiye tha, thanda mila",
        "my {d} was freezing", "cheese had gone hard, totally cold",
    ],
    ("cold_food", "sarcasm"): [
        "loved my cold {d}, very refreshing", "nice, ice cold {d}, just what i wanted in winter",
        "thanks for the free fridge service, {d} was chilled",
    ],
    ("cold_food", "neutral"): [
        "bit cold but taste was fine", "slightly cold, reheated it", "{d} was warm-ish, ok",
        "food was a bit cold today",
    ],
    ("wrong_item", "negative"): [
        "got veg instead of chicken", "ordered {d}, got {d2}", "missing the raita", "half my order missing",
        "wrong order delivered", "dessert was missing from the bag", "galat order aaya", "where is my coke?? not in bag",
        "they sent someone else's order", "{d} missing from my order", "asked for no onion, full of onion",
        "ordered 2 {d} got only 1", "mera {d} kahan hai, bag mein nahi tha", "got {d2}, i never ordered that",
        "paid for extra cheese, no cheese", "the wrong {d} came",
    ],
    ("wrong_item", "sarcasm"): [
        "thanks for the surprise, i ordered {d} and got {d2}", "love the mystery box, ordered {d} got {d2}",
        "great job, half the order is missing",
    ],
    ("wrong_item", "neutral"): [
        "one item missing but they refunded", "got a different drink, no issue", "small mixup in the order, fine",
        "chutney was missing, not a big thing",
    ],
    ("rude_staff", "negative"): [
        "delivery guy was rude", "rider shouted at me", "the delivery boy argued about change",
        "customer care hung up on me", "support agent was so rude", "rider ne badtameezi ki",
        "rude behaviour by delivery partner", "rider asked me to come down 4 floors and was rude about it",
        "the restaurant staff yelled at me on the phone", "rider threw the bag at the gate",
        "chat support was very rude when i asked about my order", "delivery partner used bad language",
        "rider was rude when i asked why he was late", "staff ka attitude bahut kharab hai",
        "rider refused to come to the door and was rude",
    ],
    ("rude_staff", "sarcasm"): [
        "lovely rider, shouted at me for asking where he was", "very polite support... hung up on me twice",
        "great manners, rider threw my food at the gate",
    ],
    ("rude_staff", "neutral"): [
        "rider was a bit impatient but ok", "support was not very friendly", "rider seemed in a hurry, whatever",
    ],
    ("price", "negative"): [
        "way too expensive", "rs {p} for a small {d}??", "delivery charge is more than the food",
        "prices went up again", "bahut mehenga hai", "surge fee of rs {p} at 9pm, really?", "not worth the money",
        "hidden charges at checkout", "packing charge rs {p}, for what?", "{d} costs double here than in the shop",
        "paid rs {p} and portion was tiny", "taxes and fees doubled my bill", "itna paisa for this {d}",
        "too costly for students", "overpriced {d}",
    ],
    ("price", "sarcasm"): [
        "great value, rs {p} for 4 pieces of paneer", "wow so cheap, only rs {p} for a {d}",
        "love paying rs {p} delivery fee for 1 km",
    ],
    ("price", "neutral"): [
        "bit pricey", "prices are ok, nothing special", "a little costly but fine", "fees are slightly high",
    ],
    ("price", "positive"): [
        "pricey but worth it", "good value for money, combo offer was nice", "cheap and filling, rs {p} only",
        "great deal with the coupon",
    ],
    ("app_issue", "negative"): [
        "app crashed during payment", "payment deducted but order not placed", "coupon code not working",
        "app keeps logging me out", "cant track my order, map is stuck", "app hang ho gaya", "otp never came",
        "refund still not in my account after 7 days", "app is so slow", "cannot add address in the app",
        "app shows error 500 at checkout", "double payment taken, app showed failed", "update ke baad app khul hi nahi raha",
        "promo code applied but discount not given", "the app froze 3 times while ordering",
    ],
    ("app_issue", "sarcasm"): [
        "love how the app crashes every time i pay", "great app, only crashed 4 times today",
        "nice update, now nothing loads",
    ],
    ("app_issue", "neutral"): [
        "app was a bit slow today", "had to restart the app once", "app is ok, search could be better",
        "the new app design is different, getting used to it",
    ],
    ("other", "positive"): [
        "loved the {d}", "food was amazing, will order again", "best {d} in town", "super fast delivery, hot food, happy",
        "rider was very polite", "great app, easy to use", "mast khana tha", "ekdum badhiya {d}", "10/10",
        "yummy {d}", "very tasty and fresh", "{d} was perfect", "always on time, thank you", "good packaging, no spill",
        "maza aa gaya", "my go-to app for dinner", "{d} tasted like home",
    ],
    ("other", "neutral"): [
        "ordered {d}", "it was ok", "average taste", "theek tha", "first time ordering", "same as always",
        "{d} was fine", "nothing special", "ok ok", "decent {d}", "normal experience", "not bad", "could be better",
        "not great, not terrible", "{d} was alright, nothing to complain", "same taste as last time",
    ],
    ("other", "negative"): [
        "{d} was too spicy for me", "taste was bad", "too much oil in the {d}", "found a hair in my food",
        "{d} tasted stale", "packaging leaked everywhere", "bekaar taste", "{d} was undercooked",
    ],
}
SHORT = {
    ("late_delivery", "negative"): ["late", "very late", "LATE again", "slow delivery"],
    ("cold_food", "negative"): ["cold", "cold food", "thanda"],
    ("wrong_item", "negative"): ["wrong order", "item missing", "galat order"],
    ("rude_staff", "negative"): ["rude rider", "rude", "bad behaviour"],
    ("price", "negative"): ["expensive", "too costly", "mehenga"],
    ("app_issue", "negative"): ["app crash", "app not working", "payment failed"],
    ("other", "positive"): ["good", "nice", "tasty", "loved it", "superb"],
    ("other", "neutral"): ["ok", "fine", "average"],
}
# a second, milder complaint after the main one: the theme stays the main one
ALSO = {
    "late_delivery": ["also came a bit late", "and it was late too", "plus 20 min delay"],
    "cold_food": ["and the food was a bit cold", "also it was cold", "thoda thanda bhi tha"],
    "wrong_item": ["one dip was missing too", "and the raita was missing", "also no spoon"],
    "rude_staff": ["rider wasn't very friendly either", "and the rider was rude", "support didn't help"],
    "price": ["and pricey as usual", "also too expensive", "for rs 400!"],
    "app_issue": ["app was slow too", "and the coupon failed", "app crashed once also"],
}
OPENERS = ["", "", "", "", "ordered dinner last night", "yaar", "bhai", "3rd time this month", "ordered for my family",
           "hostel order", "honestly", "seriously", "TiffinRocket"]
CLOSERS = {
    "negative": ["", "", "never ordering again", "worst", "1 star", "bekaar", "pathetic", "disappointed",
                 "please fix this", "uninstalling", "kya bakwas hai"],
    "sarcasm": ["", "great job", "well done TiffinRocket", "amazing service", "thanks a lot"],
    "neutral": ["", "", "", "ok", "chalega", "will see next time"],
    "positive": ["", "will order again", "thanks!", "keep it up", "recommended", "love it"],
}
EMOJI = {"negative": ["😡", "😤", "👎", "🤬", "😞"], "sarcasm": ["🙄", "👏", "🙃", "😂", "🤡", "🥶"],
         "neutral": ["😐", "🤷", ""], "positive": ["😋", "❤️", "👍", "🔥", "😍", "🙏"]}
# every week each problem gets a base share, and three random problems get an extra spike (biggest first)
BASE, SPIKES = 0.07, [0.12, 0.07, 0.05]
# praise before a complaint, and a small grumble after praise: the sentiment stays the main one
BUT = ["food was tasty but", "taste was great but", "love the {d} but", "khana accha tha but", "usually good but",
       "nice packaging but"]
GRUMBLE = ["a bit oily though", "could be spicier", "box was a bit small", "bit pricey but ok", "came a little late but fine",
           "only the raita was missing, no problem"]
TONE = {  # how a problem review is written: plain complaint, sarcastic, neutral, positive
    "problem": (["negative", "sarcasm", "neutral", "positive"], [70, 12, 15, 3]),
    "other": (["positive", "neutral", "negative"], [60, 25, 15]),
}


def seed_of(text: str) -> int:
    return int(hashlib.sha256(text.strip().lower().encode()).hexdigest()[:12], 16)


def typo(word: str, rng: random.Random) -> str:
    if len(word) < 4 or not word.isalpha():
        return word
    i = rng.randrange(1, len(word) - 1)
    kind = rng.randrange(4)
    if kind == 0:
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]   # swap two letters
    if kind == 1:
        return word[:i] + word[i + 1:]                          # drop a letter
    if kind == 2:
        return word[:i] + word[i] * 3 + word[i + 1:]            # sooo
    return word[:i] + rng.choice("aeiou") + word[i + 1:]        # wrong vowel


def fill(phrase: str, rng: random.Random) -> str:
    d, d2 = rng.sample(DISHES, 2)
    return phrase.format(n=rng.choice([45, 50, 60, 70, 75, 90, 100, 120]), d=d, d2=d2,
                         p=rng.choice([199, 249, 299, 349, 450, 99, 79, 59]))


def review(theme: str, rng: random.Random) -> tuple[str, str, str]:
    """One review for a theme: its text, theme and sentiment. Like real labels, borderline reviews could go
    either way (a mild complaint: neutral or negative? two equal complaints: which one?), so some are a coin flip."""
    tones, weights = TONE["other" if theme == "other" else "problem"]
    tone = rng.choices(tones, weights)[0]
    if (theme, tone) not in PHRASES:
        tone = "negative"
    sentiment = "negative" if tone == "sarcasm" else tone
    if (theme, sentiment) in SHORT and tone != "sarcasm" and rng.random() < 0.12:
        text = rng.choice(SHORT[(theme, sentiment)])
    else:
        main = fill(rng.choice(PHRASES[(theme, tone)]), rng)
        if theme != "other" and tone == "negative":
            r = rng.random()
            if r < 0.2:
                main = fill(rng.choice(BUT), rng) + " " + main
                sentiment = rng.choice(["negative"] * 3 + ["neutral"])
            elif r < 0.3:
                second = rng.choice([t for t in PROBLEMS if t != theme])
                main += rng.choice([" and ", ", plus ", ". also "]) + fill(rng.choice(PHRASES[(second, "negative")]), rng)
                theme = rng.choice([theme, second])
        if theme != "other" and tone == "neutral" and rng.random() < 0.35:
            sentiment = "negative"
        parts = [rng.choice(OPENERS), main]
        if theme != "other" and rng.random() < 0.2:
            parts.append(rng.choice(ALSO[rng.choice([t for t in PROBLEMS if t != theme])]))
        if theme == "other" and tone == "positive" and rng.random() < 0.2:
            parts.append(rng.choice(GRUMBLE))
            sentiment = rng.choice(["positive"] * 3 + ["neutral"] * 2)
        parts.append(rng.choice(CLOSERS[tone]))
        text = ". ".join(p for p in parts if p)
    words = [typo(w, rng) if rng.random() < 0.05 else w for w in text.split(" ")]
    text = " ".join(words)
    r = rng.random()
    text = text.lower() if r < 0.5 else text.upper() if r < 0.53 else text[:1].upper() + text[1:]
    if rng.random() < 0.45:
        text += " " + rng.choice(EMOJI[tone]) * rng.choice([1, 1, 2, 3])
    if rng.random() < 0.15:
        text += rng.choice(["!!", "!!!", "...", "??"])
    return text.strip(), theme, sentiment


def make_rows(seed_text: str, start: date, weeks: int, per_week: int) -> list[dict]:
    """per_week reviews for each of `weeks` weeks from `start` (a Monday), all with their true labels."""
    rng = random.Random(seed_of(seed_text))
    rows = []
    for w in range(weeks):
        order = rng.sample(PROBLEMS, len(PROBLEMS))
        quota = {t: round((BASE + spike) * per_week) for t, spike in zip(order, SPIKES + [0, 0, 0])}
        quota["other"] = per_week - sum(quota.values())
        themes = [t for t, k in quota.items() for _ in range(k)]
        rng.shuffle(themes)
        day0 = start + timedelta(weeks=w)
        for theme in themes:
            text, theme, sentiment = review(theme, rng)
            rows.append({"date": (day0 + timedelta(days=rng.randrange(7))).isoformat(), "text": text,
                         "theme": theme, "sentiment": sentiment})
    rows.sort(key=lambda r: r["date"])   # stable: same-day reviews keep their order
    for i, r in enumerate(rows, 1):
        r["review_id"] = f"R{i:05d}"
    return rows


def plan(email: str) -> tuple[date, int]:
    """The first Monday of this student's data and the number of reviews per week."""
    rng = random.Random(seed_of(email))
    return date(2026, 9, 7) + timedelta(weeks=rng.randrange(4)), rng.randrange(350, 400)


def make(email: str, out: Path = HERE, labelled: int = 600) -> Path:
    start, per_week = plan(email)
    rows = make_rows(email, start, 4, per_week)
    rng = random.Random(seed_of(email) + 1)
    keep = set(rng.sample(range(len(rows)), labelled))
    for i, r in enumerate(rows):
        if i not in keep:
            r["theme"] = r["sentiment"] = ""
        elif rng.random() < 0.03:   # the intern's mistakes
            r["theme"], r["sentiment"] = rng.choice(THEMES), rng.choice(SENTIMENTS)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "reviews.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--me", required=True, help="the email your invitation was sent to")
    args = ap.parse_args()
    p = make(args.me)
    print(f"made {p.name} for {args.me.strip().lower()}")
