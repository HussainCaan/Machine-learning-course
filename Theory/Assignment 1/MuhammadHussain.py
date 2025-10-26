import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import apriori, association_rules

data = pd.read_csv("Market data.csv")

df = pd.DataFrame(data)
df = df.drop('Unnamed: 0',axis=1)


def run_apriori(data,min_support,confidence,lift):    
    frequent_itemsets = apriori(data, min_support=min_support, use_colnames=True)
    rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=confidence)
    print(frequent_itemsets)
    print(rules)
