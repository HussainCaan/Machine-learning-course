import streamlit as st
import pandas as pd
from MuhammadHussain import run_apriori 

st.title("Apriori Algorithm Association Rules")

dataset = st.file_uploader("Market data", type="csv")

if dataset is not None:
    df = pd.read_csv(dataset)
    st.write("Data Preview:", df.head())

    min_support = st.slider("Minimum Support", 0.0, 1.0, 0.01)
    min_confidence = st.slider("Minimum Confidence", 0.0, 1.0, 0.5)
    min_lift = st.slider("Minimum Lift", 1.0, 10.0, 1.0)

    if st.button("Generate Association Rules"):
        rules = run_apriori(df, min_support, min_confidence, min_lift)  
        st.write("Generated Association Rules:")
        st.dataframe(rules)
