# RAG evaluation demo

A small retrieval-augmented generation (RAG) pipeline on Google Cloud Vertex AI with Gemini, plus a simple evaluation set to check its answers.

## What it does

1. **Corpus:** a few short passages from my undergraduate thesis on lane-change decisions for autonomous vehicles.
2. **Embeddings:** each passage is embedded with `text-embedding-005`.
3. **Retrieval:** a question is embedded and the top 3 passages are picked by cosine similarity.
4. **Answer:** `gemini-2.5-flash` answers using only the retrieved passages.
5. **Evaluation:** four test questions, each with expected keywords. One question (the project budget) is deliberately not covered by the corpus.

## What I learned

The keyword test marked the budget question as a failure, even though the right behaviour is to say the answer is not in the documents. Retrieval was working: the budget is simply not in any passage. So the fix is a refusal policy and a check that rewards honest "not in the document" answers, not better chunking. Keyword matching alone is too blunt to judge a RAG system.

## Run it

```bash
pip install -r requirements.txt
export GOOGLE_CLOUD_PROJECT=your-project-id
gcloud auth application-default login
jupyter notebook rag_evaluation_demo.ipynb
```

You need a Google Cloud project with the Vertex AI API enabled.

## Tools

Python, Google Cloud Vertex AI, Gemini, embeddings, NumPy
