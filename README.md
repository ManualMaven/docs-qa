# Mini Docs Q&A Assistant

A simple Python app that turns Markdown documentation into searchable context.

## What it does

- loads Markdown documentation files
- splits them into chunks
- uses TF-IDF similarity to retrieve the most relevant passages
- returns top matches for a user question

## Why I built it

I wanted to explore how documentation can be transformed into structured context for search, question answering, and AI-assisted workflows.

## How to run on Mac

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install streamlit scikit-learn
streamlit run app.py
