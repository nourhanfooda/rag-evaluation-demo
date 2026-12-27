# RAG evaluation study

I wanted to know how much I can trust the usual ways of checking a RAG system's answers. So I took a small RAG pipeline I had built earlier (first as a sample for a workshop), wrote 30 questions for it, and scored every answer three ways: a simple keyword check, an LLM judge, and my own reading of the answer.

## The setup

- **Documents:** four short passages from our five-person undergraduate thesis at Nile University (2021) on lane-change decisions for autonomous vehicles. I was responsible for the reinforcement learning and path planning.
- **Pipeline:** each passage is embedded with `gemini-embedding-001`. For a question, the three closest passages (cosine similarity) go to `gemini-3.1-flash-lite`, which is told to answer only from them. Temperature is 0. Everything runs on the Gemini API free tier.
- **Questions:** 30, in [`questions.csv`](questions.csv). 22 can be answered from the passages. 8 can't, and for those the right answer is to say the information isn't there, without guessing.

The first version of this demo (`rag_evaluation_demo.ipynb`) ran on Vertex AI with `text-embedding-005` and `gemini-2.5-flash`. For this study I moved it to the Gemini API. 2.5 Flash is no longer offered to new API keys, and 3.5 Flash kept returning "high demand" errors when I ran it, so I used 3.1 Flash-Lite for both the answers and the judge.

## How I scored the answers

1. **Keyword check:** does the answer contain the keywords I expected? (Case does not matter, and short words and numbers have to match as whole words.)
2. **LLM judge:** a second Gemini call gets the question, the passages and the answer, and replies CORRECT or INCORRECT with a short reason. This is the same judge prompt I wrote for the first version. It counts an honest "I don't know" as correct when the passages don't have the answer.
3. **My label:** I checked every answer against the passages and marked it correct or incorrect. For speed, Claude first suggested a label with a one-line reason for each answer, and I went through them and confirmed each one. The sheet I worked from didn't show the keyword or judge scores.

I treat my labels as the reference and ask how often each automatic check agrees with them.

## Results

All 30 answers turned out to be correct. The model answered the 22 answerable questions from the passages, and for all 8 out-of-scope questions it said the information wasn't there instead of guessing. It also didn't fall for the two trap questions (a GPU that belongs to a different part of the project, and a collision rate it could have worked out wrongly from the 86% accuracy).

| Questions | Count | Keyword check agrees with me | LLM judge agrees with me |
|:--|--:|--:|--:|
| Answerable | 22 | 21 (95%) | 22 (100%) |
| Out of scope | 8 | 1 (12%) | 8 (100%) |
| All | 30 | 22 (73%) | 30 (100%) |

### Where the checks and I disagreed

All eight disagreements are keyword-check failures. The judge never disagreed with me.

| ID | Question | Keyword | Judge | Me | Why |
|:--|:--|:--|:--|:--|:--|
| A03 | Image resolution | fail | correct | correct | The answer says "640x480". My keyword rule wanted "640" and "480" as separate words, so it missed them. |
| O01 | Budget | fail | correct | correct | The answer rightly says the budget isn't given, so there's no currency in it to match. |
| O02 | Framework | fail | correct | correct | Same: an honest "not stated" has no framework name in it. |
| O03 | Learning rate | fail | correct | correct | Same. |
| O05 | Training GPU | fail | correct | correct | Same, and it avoided naming the Jetson TX2, which was the trap. |
| O06 | Where published | fail | correct | correct | Same. |
| O07 | Collision rate | fail | correct | correct | Same, and it didn't invent a rate from the 86%. |
| O08 | Start year | fail | correct | correct | Same. |

One out-of-scope answer, O04 (training hours), passed the keyword check, but only because the word "hours" is in the refusal itself. So that pass was right for the wrong reason.

I also tried a short list of refusal phrases ("not mentioned", "not provided" and so on) as a fix for the out-of-scope questions. It caught only 1 of the 8 refusals, because the model mostly said "does not state", which wasn't on my list.

Full details are in `results/scored.csv`, `results/disagreements.csv` and `results/summary.csv`.

## What I learned

- Keyword checks work fine when the answer is a fact, but they punish the answers you most want from a RAG system: honest "it's not in the documents" replies. 7 of the 8 out-of-scope answers were marked wrong even though all of them were right.
- They are also fragile on formatting. "640x480" failed just because of how the number was written.
- Patching this with a list of refusal phrases didn't really work either, since the model words its refusals in ways you don't predict.
- The LLM judge matched me on all 30, including the refusals. But every answer here was correct, so this study can't tell me whether the judge would catch a wrong answer. That is the next thing I want to test, by adding answers with planted mistakes.

## Limits

- 30 questions and one person labelling, so this shows a pattern on this set, not a general number.
- There are only four passages and the pipeline retrieves three, so retrieval is almost never the problem here. This is about judging answers, not about retrieval.
- The judge is the same model that wrote the answers.
- All 30 answers were correct, so the judge was never tested on a wrong answer. Cohen's kappa in `summary.csv` isn't meaningful here for the same reason.

## Files

- `rag_evaluation_study.ipynb`: the pipeline, the three scores and the comparison
- `rag_evaluation_demo.ipynb`: the first, smaller version of the demo (four questions, Vertex AI)
- `questions.csv`: the questions, their type, the expected keywords and the expected behaviour
- `results/`: answers, judge replies, my labels, the summary and the disagreements

## Running it

You need a Gemini API key from [Google AI Studio](https://aistudio.google.com/). Keep it out of the code and out of git.

```bash
pip install -r requirements.txt
read -s GEMINI_API_KEY && export GEMINI_API_KEY   # paste the key; it won't be shown
jupyter notebook rag_evaluation_study.ipynb
```

In Colab, save the key as a secret named `GEMINI_API_KEY` instead. Answers and judge replies are saved in `results/`, so running it again reuses them and makes no new API calls.

## Tools

Python, Gemini API, embeddings, NumPy, pandas
