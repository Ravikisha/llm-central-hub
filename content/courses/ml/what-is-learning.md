---
title: "What is learning?"
summary: "Learning means the program's rules come from examples, and it is judged on examples it has never seen."
---

Suppose you want a program to flag spam email. You could write rules by hand: "if the subject says FREE, flag it." Spammers change their words, so the rules go stale. Machine learning takes a different route. You give the program labelled examples, and it finds the rule itself.

The key word is **generalise**. A model is useful only if it works on emails it has never seen, not just the ones it learned from.

## Two ways to build a program

Look at the diagram. In traditional programming you supply rules and data, and the program produces answers. In machine learning you supply data with the answers already attached, and the learning algorithm produces a **model**: a set of learned rules you can apply to new data.

```mermaid
flowchart LR
  R["Hand-written rules"] --> P["Program"]
  D["Input data"] --> P
  P --> O["Answers"]
  D2["Input data"] --> L["Learning algorithm"]
  A["Example answers"] --> L
  L --> M["Learned model"]
  M --> O2["Answers on new data"]
```

## The idea

A **label** is the answer attached to an example, such as "spam" or "not spam". A **feature** is a measurable property of an example, such as "contains the word free". A **model** maps features to a prediction.

Learning is a search. The algorithm tries a rule, checks how many examples it gets right, and keeps the rule if it does better. Good learners search efficiently, but the principle is always the same: adjust the model until its predictions match the labels on the examples you have.

Counting is the simplest kind of learning, and it already works. Take ten emails. Four contain the word "free", and three of those four are spam. Of the six without "free", one is spam. Those counts are the learned rule, and no one wrote them down by hand.

## Three common setups

Most problems fall into one of three groups, depending on what feedback the algorithm sees:

- **Supervised learning** gives the model examples paired with labels, like spam emails or house prices, and teaches it to predict the label for new inputs.
- **Unsupervised learning** provides inputs with no labels at all. The model looks for structure on its own, such as grouping similar documents together.
- **Reinforcement learning** lets an agent take actions in an environment and learn from delayed rewards or penalties rather than a single right answer per example.

In every setup, the danger is memorising the training examples instead of learning the pattern behind them. A tiny lookup table can remember every email you already saw, yet fail on the very next message with a new word. Holding back a separate set of unseen examples is how you test whether real learning happened.

## Worked example

Ten labelled emails, with the feature "contains free":

| Group | Emails | Spam | Not spam |
| --- | --- | --- | --- |
| Contains "free" | 4 | 3 | 1 |
| Does not contain "free" | 6 | 1 | 5 |
| Total | 10 | 4 | 6 |

From these counts, the learned rule is a probability for each group:

$$
P(\text{spam} \mid \text{free}) = \frac{3}{4} = 0.75
$$

Here $P(\text{spam} \mid \text{free})$ is read "the probability of spam, given the word free". Its value comes from dividing the spam count in that group by the group size. In words:

- The chance an email with "free" is spam is 3 out of 4, which is 0.75.
- The chance an email without "free" is spam is 1 out of 6, which is about 0.167.

The rule "flag the email if it contains free" predicts correctly for 3 spam emails and for 5 legitimate ones. That is 8 correct out of 10, an accuracy of 0.8. The rule was found from the counts, and the accuracy was measured on the same ten emails. That last point matters, and the later lessons on validation return to it.

## Try it

The same counts in Python. Press **Run**.

```python
import numpy as np

free = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])   # 1 = contains "free"
spam = np.array([1, 1, 1, 0, 1, 0, 0, 0, 0, 0])   # 1 = spam

p_spam_if_free = spam[free == 1].mean()
p_spam_if_not = spam[free == 0].mean()
accuracy = np.mean(free == spam)                  # rule: flag if contains "free"

print("P(spam | free):", round(p_spam_if_free, 3))
print("P(spam | not free):", round(p_spam_if_not, 3))
print("accuracy of the rule:", round(accuracy, 3))
```

## Where this shows up in LLMs

A large language model is a very large model whose "features" are the tokens in its input. Its training is the same loop: predict the next token, compare with the answer in the text, and adjust the weights. Nothing about the loop is special, only the scale.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What makes a model useful, in the sense this lesson uses?",
      "options": ["It fits its training examples perfectly", "It has many hand-written rules", "It predicts well on examples it has never seen", "It uses the most features"],
      "answer": 2,
      "explain": "Training fit alone can be misleading, because a model can memorise its examples. Usefulness is measured on new data. Fitting the training set perfectly is the tempting wrong answer."
    },
    {
      "q": "In the worked example, what is the chance that an email without the word free is spam?",
      "options": ["0.75", "0.25", "0.167", "0.8"],
      "answer": 2,
      "explain": "One of the six emails without free is spam, so the chance is 1 out of 6, about 0.167. The 0.75 figure is the chance for emails that do contain free."
    },
    {
      "q": "What is a label?",
      "options": ["A measurable property of an example", "The answer attached to an example", "The rule a model learns", "The number of examples"],
      "answer": 1,
      "explain": "A label is the known answer for an example, such as spam or not spam. A feature is the measurable property, which is the other option that sounds similar."
    },
    {
      "q": "The rule 'flag if it contains free' scores 8 out of 10 on the ten emails. Why is that score not yet proof the rule works?",
      "options": ["Eight is too small a number", "The rule was found from the same ten emails it was scored on", "Accuracy can never be above 0.5", "Spam filters cannot use words"],
      "answer": 1,
      "explain": "A score on the data used to find the rule is optimistic. The fix is to score on fresh examples, which later lessons cover."
    }
  ]
}
```
