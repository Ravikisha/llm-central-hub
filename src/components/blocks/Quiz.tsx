"use client";

import { useEffect, useState } from "react";
import { hashKey, recordQuiz, useProgress } from "@/lib/progress";

export interface QuizQuestion {
  q: string;
  options: string[];
  /** zero-based index of the correct option */
  answer: number;
  explain?: string;
}

/**
 * Self-check. A reader picks an option, then presses Check. Checking is final,
 * so the first checked answer is the one that counts.
 * When every question is checked, the score is saved to this browser's
 * progress: the best score and the number of attempts.
 */
export function Quiz({ data, lessonKey }: { data: string; lessonKey?: string }) {
  let questions: QuizQuestion[] = [];
  let error: string | null = null;
  try {
    questions = JSON.parse(data).questions ?? [];
  } catch (e) {
    error = `Quiz JSON is invalid: ${e instanceof Error ? e.message : String(e)}`;
  }

  const storeKey = lessonKey ? `${lessonKey}#${hashKey(data)}` : null;
  const progress = useProgress();
  const saved = storeKey ? progress.quizzes[storeKey] : undefined;

  // staged: the option highlighted but not yet checked. picked: checked answers.
  const [staged, setStaged] = useState<Record<number, number>>({});
  const [picked, setPicked] = useState<Record<number, number>>({});
  const answered = Object.keys(picked).length;
  const correct = questions.filter((q, i) => picked[i] === q.answer).length;
  const finished = questions.length > 0 && answered === questions.length;

  useEffect(() => {
    if (finished && storeKey) recordQuiz(storeKey, correct, questions.length);
    // Recorded once per completed set; `correct` is fixed once finished.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [finished]);

  if (error) return <pre className="viz__error">{error}</pre>;

  return (
    <section className="viz viz--quiz" aria-label="Check yourself">
      <div className="viz__bar">
        <span className="viz__tag">quiz</span>
        <h3 className="viz__title quiz__title">Check yourself</h3>
        <span className="viz__lib">
          {answered} of {questions.length}
        </span>
      </div>
      <div className="quiz__body">
        <ol className="quiz__list">
          {questions.map((item, qi) => {
            const choice = picked[qi];
            const committed = choice !== undefined;
            const pending = staged[qi];
            const isRight = committed && choice === item.answer;
            return (
              <li key={qi} className="quiz__item">
                <p id={`q-${qi}-${hashKey(data)}`} className="md-title-medium quiz__q">
                  {item.q}
                </p>
                <div className="quiz__opts" role="radiogroup" aria-labelledby={`q-${qi}-${hashKey(data)}`}>
                  {item.options.map((opt, oi) => {
                    const state = !committed
                      ? pending === oi
                        ? "is-selected"
                        : ""
                      : oi === item.answer
                        ? "is-right"
                        : oi === choice
                          ? "is-wrong"
                          : "is-dim";
                    return (
                      <button
                        key={oi}
                        type="button"
                        role="radio"
                        aria-checked={(committed ? choice : pending) === oi}
                        className={`quiz__opt ${state}`}
                        disabled={committed}
                        onClick={() => setStaged((s) => ({ ...s, [qi]: oi }))}
                      >
                        <span className="quiz__dot" aria-hidden="true" />
                        <span className="quiz__label">{opt}</span>
                      </button>
                    );
                  })}
                </div>
                {!committed ? (
                  <div className="quiz__foot">
                    <button
                      type="button"
                      className="md-btn md-btn--filled quiz__check"
                      disabled={pending === undefined}
                      onClick={() => {
                        if (pending !== undefined) setPicked((s) => ({ ...s, [qi]: pending }));
                      }}
                    >
                      Check
                    </button>
                  </div>
                ) : (
                  <div
                    className={`quiz__msg ${isRight ? "quiz__msg--success" : "quiz__msg--error"}`}
                    role="status"
                  >
                    <span className="md-title-small">{isRight ? "Correct." : "Not quite."}</span>
                    {item.explain ? <span className="md-body-medium">{item.explain}</span> : null}
                  </div>
                )}
              </li>
            );
          })}
        </ol>
        {finished ? (
          <p className="quiz__score md-headline-small" aria-live="polite">
            {correct} of {questions.length} correct
          </p>
        ) : null}
        {finished && saved ? (
          <p className="quiz__saved md-body-medium">
            Best saved: {saved.best} of {saved.total}, {saved.attempts} attempt{saved.attempts === 1 ? "" : "s"}.
          </p>
        ) : !finished && saved ? (
          <p className="quiz__saved md-body-medium">
            Best saved: {saved.best} of {saved.total}.
          </p>
        ) : null}
      </div>
    </section>
  );
}
