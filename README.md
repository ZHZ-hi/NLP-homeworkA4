# Semantic Analysis System

Streamlit app for a Natural Language Processing assignment. It demonstrates:

- Word Sense Disambiguation with NLTK Lesk, POS-aware Lesk, and BERT definition similarity
- Lightweight Semantic Role Labeling with spaCy dependency parsing
- BERT contextual embedding comparison for ambiguous words

## Local Run

```bash
pip install -r requirements.txt
streamlit run semantic_analysis_app.py
```

## Streamlit Cloud Deployment

1. Push this project to a GitHub repository.
2. Open Streamlit Cloud and create a new app from the repository.
3. Set the main file path to:

```text
semantic_analysis_app.py
```

4. Keep the default branch as the branch you pushed.
5. Deploy.

The app downloads NLTK data at runtime if needed. The spaCy English model is installed through `requirements.txt`.

## Notes

- The first cold start can be slow because BERT weights are loaded from Hugging Face.
- No API keys or Streamlit secrets are required.
- Recommended Python runtime is defined in `runtime.txt`.
