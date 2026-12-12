"""Generate a small demo corpus for the CPU smoke-test.

Creates data/demo.txt with a limited but varied vocabulary so the tiny
model can learn structure and show a clear loss drop. Not a real corpus.
"""
import os
import random

random.seed(42)

SUBJECTS = [
    "The sun", "A river", "The forest", "A small robot", "The ocean",
    "A cat", "The mountain", "A book", "The moon", "A child",
    "The wind", "A star", "The garden", "A friend", "The engine",
]
VERBS = [
    "shines", "flows", "grows", "learns", "moves", "sleeps", "rises",
    "reads", "listens", "helps", "builds", "sings", "thinks", "walks",
]
ADVS = [
    "brightly", "down the valley", "toward the light", "with care",
    "every morning", "in silence", "above the clouds", "slowly",
    "with joy", "through the night", "in the rain", "under the stars",
]
TOPICS = [
    "water", "light", "music", "friendship", "the stars", "a garden",
    "knowledge", "the sea", "a machine", "the wind", "time", "a dream",
]
FACTS = [
    "is a liquid that flows.", "is a form of energy.", "is a kind of art.",
    "is a gift we share.", "can be seen at night.", "needs sun to grow.",
    "helps us understand the world.", "moves without a sound.",
    "passes whether we notice or not.", "begins when we close our eyes.",
]


def make_line():
    r = random.random()
    if r < 0.6:
        return f"{random.choice(SUBJECTS)} {random.choice(VERBS)} {random.choice(ADVS)}."
    elif r < 0.85:
        t = random.choice(TOPICS)
        return f"What is {t}? {t.capitalize()} {random.choice(FACTS)}"
    else:
        a, b = random.sample(TOPICS, 2)
        return f"{a.capitalize()} and {b} are different, yet both matter."


def main(n: int = 4000):
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "demo.txt")
    with open(path, "w", encoding="utf-8") as f:
        for _ in range(n):
            f.write(make_line() + "\n")
    print(f"Wrote {n} lines -> {path}")


if __name__ == "__main__":
    main()
