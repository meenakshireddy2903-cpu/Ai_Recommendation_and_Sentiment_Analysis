"""
==========================================================
PHASE 1: PRODUCT RECOMMENDATION SYSTEM 
==========================================================
"""
import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# STEP 1: LOAD THE DATA
# products.csv     -> what we're recommending FROM
# interactions.csv -> tells us what each customer has purchased

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

products = pd.read_csv(os.path.join(DATA_DIR, "products.csv"))
interactions = pd.read_csv(os.path.join(DATA_DIR, "interactions.csv"))

print(f"Loaded {len(products)} products")
print(f"Loaded {len(interactions)} interactions")

# STEP 2: BUILD A "TEXT PROFILE" FOR EACH PRODUCT

products["content"] = (
    products["category"] + " " +
    products["subcategory"] + " " +
    products["brand"] + " " +
    products["description"]
)


# STEP 3: CONVERT TEXT -> NUMBERS (TF-IDF)

vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(products["content"])

print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")
# shape = (number_of_products, number_of_unique_words)


# STEP 4: COMPUTE SIMILARITY BETWEEN ALL PRODUCTS

similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Quick lookup: product_id -> row number in the similarity matrix
product_index = pd.Series(products.index, index=products["product_id"])


# STEP 5: FIND WHAT A CUSTOMER HAS PURCHASED

def get_purchased_products(customer_id):
    """
    Returns the list of product_ids this customer has PURCHASED.
    We only use 'purchase' interactions here (not view/cart/wishlist)
    because a purchase is the strongest signal of genuine interest.
    """
    purchases = interactions[
        (interactions["customer_id"] == customer_id) &
        (interactions["interaction_type"] == "purchase")
    ]
    return purchases["product_id"].tolist()


# STEP 6: RECOMMEND SIMILAR PRODUCTS

def recommend(customer_id, top_n=5):
    """
    Basic content-based recommendation:
    1. Find what the customer purchased.
    2. For each purchased product, find similar products.
    3. Average the similarity scores across all their purchases.
    4. Return the top N products they haven't already bought.
    """
    purchased_ids = get_purchased_products(customer_id)

    if not purchased_ids:
        return pd.DataFrame()  # no purchase history -> can't recommend yet


    purchased_rows = [product_index[pid] for pid in purchased_ids if pid in product_index]

    if not purchased_rows:
        return pd.DataFrame()

   
    avg_similarity = similarity_matrix[purchased_rows].mean(axis=0)

 
    similarity_scores = pd.Series(avg_similarity, index=products["product_id"])

  
    similarity_scores = similarity_scores.drop(labels=purchased_ids, errors="ignore")

   
    top_product_ids = similarity_scores.sort_values(ascending=False).head(top_n).index

 
    result = products[products["product_id"].isin(top_product_ids)][
        ["product_id", "product_name", "category", "brand", "price"]
    ]
    return result


# STEP 7: TESTING IT ON A FEW CUSTOMERS

if __name__ == "__main__":

    customers = pd.read_csv(os.path.join(DATA_DIR, "customers.csv"))

    sample_customer_ids = interactions[
        interactions["interaction_type"] == "purchase"
    ]["customer_id"].drop_duplicates().head(3).tolist()

    for cust_id in sample_customer_ids:
        cust_row = customers[customers["customer_id"] == cust_id].iloc[0]
        purchased = get_purchased_products(cust_id)
        purchased_categories = products[products["product_id"].isin(purchased)]["category"].tolist()

        print("\n" + "=" * 60)
        print(f"Customer: {cust_id}  (preferred_category: {cust_row['preferred_category']})")
        print(f"Purchased categories so far: {purchased_categories}")
        print("Top 5 Recommendations:")
        print(recommend(cust_id, top_n=5).to_string(index=False))
