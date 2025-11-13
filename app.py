import streamlit as st
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
import os

PATH=os.path.join("model","darkpattern_bert_model")

tokenizer=AutoTokenizer.from_pretrained(PATH,local_files_only=True)
model=AutoModelForSequenceClassification.from_pretrained(PATH,local_files_only=True)
classifier=pipeline("text-classification",model=model,tokenizer=tokenizer,top_k=None)

st.set_page_config(page_title="Dark Pattern Detector",layout="centered")
st.title("Dark Pattern Detector")
st.write("Enter a single sentence to deceptive language patterns.")

sentence=st.text_area("Enter a sentence:", height=150)

if st.button("Analyze Sentence"):
    if not sentence.strip():
        st.warning("Please enter a sentence.")
    else:
        with st.spinner("Analyzing..."):
            results=classifier(sentence)[0]
            best=max(results, key=lambda x: x["score"])
            label,score=best["label"],best["score"]

            st.subheader("Prediction Result")
            st.write(f"**Predicted Label:** `{label}`")
            st.write(f"**Confidence Score:** `{score:.3f}`")
