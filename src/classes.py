"""The types of clothing in each dataset, in the order used by the models."""

# Fashion-MNIST: small product images, used to compare the five models
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

# Real photos: folder name in the dataset -> name shown to the user
PHOTO_CLASSES = {
    "dress": "Dress", "hat": "Hat", "longsleeve": "Long-sleeve top", "outwear": "Jacket or coat", "pants": "Trousers",
    "shirt": "Shirt", "shoes": "Shoes", "shorts": "Shorts", "skirt": "Skirt", "t-shirt": "T-shirt",
}

# Types that both datasets have, so the small CNN can be tested on real photos. Any answer in the list counts as right.
SHARED = {
    "dress": ["Dress"], "longsleeve": ["Pullover", "Shirt"], "outwear": ["Coat"], "pants": ["Trouser"],
    "shirt": ["Shirt"], "shoes": ["Sandal", "Sneaker", "Ankle boot"], "t-shirt": ["T-shirt/top"],
}
