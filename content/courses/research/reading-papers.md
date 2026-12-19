---
title: "Reading a paper in three passes"
summary: "Most papers do not deserve a full read. Three passes, each with a clear goal, let you decide quickly and read deeply only when it pays."
---

A research paper can take five hours to read properly and five minutes to decide you do not need. Most people read every paper the same way, from the first word to the last, and run out of time. The fix is to read in passes. Each pass answers one question and stops.

Follow the flow below. Each diamond is a decision you make before spending more time.

```mermaid
flowchart LR
  P1["Pass 1: title, abstract, figures"] --> D1{"Worth a full read?"}
  D1 -->|No| S["Skip it, note the topic"]
  D1 -->|Yes| P2["Pass 2: method and results"]
  P2 --> D2{"Do the claims match the figures?"}
  D2 -->|No| Q["Write down the gap"]
  D2 -->|Yes| P3["Pass 3: deep read with questions"]
  P3 --> R["Reimplement or reproduce one piece"]
```

## Pass one: the outline

Read the title, the abstract, the section headings, and every figure and table. Skip the body. This pass takes about ten minutes and answers one question: what is the claim, and what is the evidence for it?

The abstract usually states a problem, a method, and a result. Turn those into one sentence in your own words. If you cannot, the paper is either unclear or not about what you need. The figures are often more honest than the text. A bar chart with no error bars, or a learning curve that has not flattened, tells you something the prose may hide.

At the end of pass one, write three lines: the problem, the claimed result, and the single figure that would convince you. If that figure is not in the paper, note it.

## Pass two: method and results

Now read the method and the results sections. Ignore the proofs and the long appendices for the moment. Your question is: could I describe what they did to a colleague, and could I tell whether the numbers support the claim?

Keep a list of every setting the paper uses: the dataset, the baseline, the metric, the number of runs, the training budget. Papers often hide the choices that matter in one sentence. When a result depends on a choice, circle it.

Check the claims against the tables. Does the proposed method beat the baselines by a margin larger than the spread across runs? Were the baselines tuned as hard as the proposed method? If you cannot answer, the paper is not wrong, but it is not yet persuasive to you.

## Pass three: the deep read

Read the whole paper, including the appendix, slowly. Write questions in the margin as you go. Good questions are specific: "why is the learning rate fixed for the baseline?" is useful, "is this good?" is not.

Then try to rebuild one piece. Implement the core update on a toy problem, or derive one equation yourself. You will find the gaps that prose skips. This pass is also where you decide whether to reproduce the paper, which is the subject of the next lesson.

## The worked example

Suppose you find a paper on a new optimizer, and its title and abstract claim faster training. In pass one you look at the figures. Figure 2 plots loss against training steps, with one line for the new method and one for the standard method. The new line drops faster early on, but the two lines end at almost the same height, and there is only one run per line. (This example is hypothetical, and so are the lines in the figure.)

In pass two you note that the paper compares against the standard optimizer with default settings, and that the new method has its own tuned learning rate. You write the gap down: the baseline was not tuned. Your conclusion from two passes is "possibly faster early training, not yet shown to be better at convergence, and the comparison may be unfair." That is a useful answer, and it took about thirty minutes.

## Where this shows up in LLMs

Most of the progress in language models is reported in papers, blog posts, and model cards that look like papers. Reading them in passes lets you keep up with a field that publishes far more than anyone can read in full, and it protects you from building on a claim that rests on one untuned baseline.

```python
# A reading log that tracks which of the three questions are answered.
paper = {
    "title": "Hypothetical optimizer paper",
    "pass1": {"problem": True, "claim": True, "key_figure": True},
    "pass2": {"settings_listed": True, "baseline_tuned": False},
    "pass3": {"questions_written": False, "one_piece_rebuilt": False},
}

for stage, checks in paper.items():
    if stage == "title":
        continue
    open_items = [name for name, done in checks.items() if not done]
    print(stage, "open:", open_items if open_items else "none")
```

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What is the main goal of pass one?",
      "options": ["Check every proof", "Reproduce the main table", "Write a related work section", "Decide whether the paper is worth a full read"],
      "answer": 3,
      "explain": "Pass one is a fast filter. You read the outline and figures to decide whether deeper work pays. Proofs and reproduction come later, if at all."
    },
    {
      "q": "In the optimizer example, why was the paper's result weaker than the title suggested?",
      "options": ["The baseline was not tuned and there was one run per line", "The figure had no title", "The new method used a GPU", "The paper had no abstract"],
      "answer": 0,
      "explain": "A comparison is only fair when both sides get comparable effort. An untuned baseline and a single run make the early-training gap hard to trust."
    },
    {
      "q": "Which is the best question to write in the margin during pass three?",
      "options": ["Is this good?", "Is the font readable?", "Why is the learning rate fixed for the baseline?", "Who wrote this?"],
      "answer": 2,
      "explain": "A good question names a specific choice and can be checked. Vague judgements do not tell you what to look for next."
    }
  ]
}
```
