---
title: "Writing it up"
summary: "A paper is a set of claims, each backed by evidence. Write each section to do one job, and never state a claim your experiments do not support."
---

You have a result. It is tempting to start writing from the beginning, with a long introduction about the history of the field, and to save the results for last. Most good papers are written the other way round. Decide what you claim, decide what evidence supports each claim, and then write the sections that carry them to the reader.

A paper is an argument. The reader wants to know what you found, why it matters, how you know, and where it stops being true. Each section answers one of those questions.

```mermaid
flowchart TB
  C1["Claim 1: method beats baseline on task T"] --> E1["Table 1: main comparison, 5 seeds, tuned baselines"]
  C2["Claim 2: gain comes from component A"] --> E2["Table 2: ablation removing A"]
  C3["Claim 3: gain holds with small training data"] --> E3["Figure 3: learning curve"]
  E1 --> L["Limitations: one dataset, one language"]
  E2 --> L
  E3 --> L
  L --> ABS["Abstract: states only C1, C2, C3"]
```

Read the diagram from the bottom up. Every claim in the abstract needs an arrow to a piece of evidence. If a claim has no arrow, cut it or run the experiment. The limitations box is not a confession. It marks where your evidence stops.

## The abstract

The abstract is a summary for someone deciding whether to read the rest. In about 150 to 250 words, it states the problem, what you did, the main result with its number, and the scope. Write it last, after you know what the results say. Check each sentence against a table. If the abstract says "substantially better", the table should show a gap that survives your uncertainty estimates. If it does not, change the word.

## The introduction

The introduction states the problem, the gap in what is known, your approach, and your contributions as a short list of specific claims. It does not need to survey the whole field. Two or three sentences on why the problem matters are enough. The last paragraph should answer "what did you find?" in plain words, so a reader who stops there still knows the result.

## The method

The method section should let a competent reader reimplement your approach. Name every component, define every symbol once, and state every choice that could change the result: the data, the training budget, the hyperparameters, the stopping rule. If a choice was made by tuning, say how. Hidden choices are where reproductions fail.

## The experiments

The experiments section is where claims meet evidence. For each claim, state the question, the setup (the same control and seed rules you would use for any experiment), the table or figure that answers it, and what the result shows. Report the spread over seeds next to the mean. Include the ablations that the method depends on. Describe the tuning given to baselines, so the reader can judge the comparison.

## Related work

Related work places your contribution among others. Group prior work by the question it answers, not by author. Be fair to competitors: state what they did well, then state what your paper does differently. Do not cite a result you have not read, and do not paraphrase a number you cannot check. If you cannot find the source for a number, leave it out.

## The worked example

Suppose your results are the one-table comparison and the ablation from the previous lesson, on one dataset with five seeds. The honest claims are: the method beats the tuned baseline on that dataset by a margin larger than the seed spread, and the gain is mostly from component A. The overstated version would be "our method improves language understanding". The evidence covers one dataset, so the claim must say so. A correct sentence reads: "On dataset D, the method improves accuracy over a tuned baseline, and an ablation attributes most of the gain to component A." Every word in that sentence maps to a table. A useful test for each claim: if $\Delta$ is the measured gain and $\sigma$ is the spread over seeds, the claim "the method is better" needs $\Delta$ clearly larger than $\sigma$, and the sentence should say how many seeds produced that spread.

## Where this shows up in LLMs

Language model papers are read by many people who cannot run the models, so the evidence in the text is all they have. Claims such as "scales better" or "more reliable" need a curve, a range of sizes, and a stated metric. Many disputes about model results are really disputes about a claim that was wider than its evidence. Matching the claim to the evidence is the single most useful habit you can build.

The block below keeps a claim-evidence map as plain data and flags any claim with no evidence attached. The claims and table names are fictional.

```python
claims = {
    "C1: beats tuned baseline on dataset D": ["Table 1"],
    "C2: gain comes mostly from component A": ["Table 2"],
    "C3: gain holds with small training data": [],
}

for claim, evidence in claims.items():
    if evidence:
        print("supported by", ", ".join(evidence), "->", claim)
    else:
        print("NO EVIDENCE, cut or run an experiment ->", claim)
```

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In what order is a good paper usually written?",
      "options": ["Introduction, then method, then results, then abstract", "Abstract first, then the experiments are added to fit it", "Decide the claims and evidence first, then write the sections that carry them", "Related work first, then everything else"],
      "answer": 2,
      "explain": "Claims and evidence define what the sections must say. Writing the abstract first, before knowing the results, invites overstatement. Writing it last keeps it honest."
    },
    {
      "q": "A paper says its method 'improves language understanding' but tests on one dataset. What is wrong?",
      "options": ["The claim is wider than the evidence", "Nothing, because the method is new", "The abstract should be longer", "Related work is missing"],
      "answer": 0,
      "explain": "One dataset supports a claim about that dataset. A claim about language understanding in general needs evidence across tasks, or it must be scoped down."
    },
    {
      "q": "Why should the limitations be stated openly?",
      "options": ["Reviewers reward papers that admit failure, so the result is more likely to be accepted", "They replace the need for ablations", "They are required to be exactly one paragraph", "They mark where the evidence stops, so readers can judge the claims"],
      "answer": 3,
      "explain": "Limitations tell the reader the boundary of the claims. They do not excuse a weak result, and they cannot replace the missing experiment."
    },
    {
      "q": "A reader wants to check a claim in the abstract. Where should they look first?",
      "options": ["The related work section", "The table or figure linked to that claim", "The author's homepage", "The acknowledgements"],
      "answer": 3,
      "explain": "Each abstract claim should point to a specific table or figure. If you cannot name one, the claim is not yet supported."
    }
  ]
}
```
