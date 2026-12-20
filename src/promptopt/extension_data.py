"""FormatLab extension. Each template covers all 48 combinations exactly once."""
from itertools import product
import random

from promptopt.data.tasks import FORMATS

VOCAB = {
    "pilot": "pony shellac locust attic swamp almond season seal chime petal basil pen saffron cabin purse gate",
    "train": "wolf zebra plumage ice tea crow cat needle perch glove scarf pilot camera screen chipmunk coffee oat jug copper grill muffin trout pan pond rug shawl ankle cable ringlet beetroot surf beak",
    "validation": "butterfly tuna suitcase canvas cello sleeve blouse salmon sandwich elephant shellfish lace cobweb gardenia silk cracker oyster radio peppercorn singer motor factory biscuit cake",
    "test": "airplane apricot apron badge bakery barrel beaver beet bench bicycle birch blanket board boat book bowl bracelet broom bubble bucket carpet carrot chicken chimney circle clock coat coconut coin compass cookie couch crown cup deer dinosaur dog donkey door duck feather fence flag fork fountain giraffe goat goose grass guitar hammer hat horse house jacket jar ladder lion lizard magnet monkey mouse mushroom onion parrot penguin pillow pizza plate potato pumpkin rainbow ring robot roof rope ruler saddle sailor scissors sheep shirt shoe sink skirt snake snowball sock squirrel starfish sun sword table tennis tomato toothbrush towel tractor tree umbrella vase window worm yacht",
}

TEMPLATES = {
    "pilot": ["Input words: {x}. Use {order} and {case}. Output only {fmt}."],
    "train": [
        "Here is a list: {x}. Write the words in {order} in {case}. Return only {fmt}.",
        "Transform {x}. Use {case} and {order}. Provide exactly {fmt}.",
        "Words to process: {x}. Apply {order}, then {case}. Respond with just {fmt}.",
    ],
    "validation": [
        "Given the sequence {x}, write the words in {case} and {order}. Only output {fmt}.",
        "Your list is {x}. Follow {order} and use {case}. The reply must contain only {fmt}.",
    ],
    "test": [
        "Take the following items: {x}. Arrange them in {order} using {case}. Return just {fmt}.",
        "Input list: {x}. Keep to {case} and {order}. Output nothing except {fmt}.",
        "For the words {x}, use {order} and convert to {case}. Give only {fmt}.",
        "The source list is {x}. Put these words in {case} in {order}. Respond only with {fmt}.",
        "Reformat these terms: {x}. Write them in {order} with {case}. Produce only {fmt}.",
        "Start with {x}. Use {case} for each word and apply {order}. Answer with {fmt} only.",
        "You have the words {x}. Arrange the list in {order}. Use {case}. Send only {fmt}.",
        "Source words: {x}. Apply {case} to all items and use {order}. Reply solely with {fmt}.",
        "Process the list {x}. Follow {order} and write in {case}. Limit the reply to {fmt}.",
        "Convert the sequence {x} to {case}, using {order}. Give me just {fmt}.",
    ],
}


def tasks(split):
    rng = random.Random("formatlab-extension-20261221-" + split)
    vocab = VOCAB[split].split()
    used = set()
    result = []
    for block, template in enumerate(TEMPLATES[split]):
        for kind, n, upper, reverse in product(FORMATS, (2, 3), (False, True), (False, True)):
            words = rng.sample(vocab, n)
            while tuple(sorted(words)) in used:
                words = rng.sample(vocab, n)
            used.add(tuple(sorted(words)))
            query = template.format(x=", ".join(words), fmt=FORMATS[kind],
                                    case="uppercase" if upper else "lowercase",
                                    order="reverse order" if reverse else "original order")
            result.append(dict(id=f"ext-{split}-{len(result)+1:03d}", split=split,
                               group=f"ext-{split}-{block}-{kind}", query=query, kind=kind,
                               words=words, upper=upper, reverse=reverse))
    return result
