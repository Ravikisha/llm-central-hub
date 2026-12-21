"use client";

import { useMemo, useSyncExternalStore } from "react";

/**
 * Learner progress, kept in this browser (localStorage).
 *
 * Shape (v2):
 *   completed: lesson key ("course/lesson") -> time it was marked done (ms)
 *   quizzes:   quiz key ("course/lesson#hash") -> best score and attempt count
 *   bookmarks: lesson key ("course/lesson") -> true when bookmarked
 *   notes:     lesson key ("course/lesson") -> plain text note (max 2000 chars)
 *   last:      the lesson most recently opened, for "pick up where you left off"
 *
 * No account and no server. Export and import let a learner move the notebook
 * between browsers by hand. The store is versioned, and v1 data is migrated.
 */

const KEY = "aihub:progress:v2";
const LEGACY_KEY = "aihub:progress:v1";
const EVENT = "aihub:progress";
const FORMAT = "llm-central-hub/progress";
export const MAX_NOTE_LENGTH = 2000;

export interface QuizRecord {
  best: number;
  total: number;
  attempts: number;
  at: number;
}

export interface Progress {
  completed: Record<string, number>;
  quizzes: Record<string, QuizRecord>;
  bookmarks?: Record<string, boolean>;
  notes?: Record<string, string>;
  last?: string;
}

const EMPTY: Progress = { completed: {}, quizzes: {}, bookmarks: {}, notes: {} };

function safeGet(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

/** Accepts v2 data, and v1 data where completed values were `true`. */
function normalise(input: unknown): Progress {
  const p = (input ?? {}) as Partial<Record<keyof Progress, unknown>>;
  const completed: Record<string, number> = {};
  for (const [k, v] of Object.entries((p.completed as Record<string, unknown>) ?? {})) {
    if (typeof v === "number") completed[k] = v;
    else if (v === true) completed[k] = 0;
  }
  const quizzes: Record<string, QuizRecord> = {};
  for (const [k, v] of Object.entries((p.quizzes as Record<string, QuizRecord>) ?? {})) {
    if (v && typeof v.best === "number" && typeof v.total === "number") {
      quizzes[k] = {
        best: v.best,
        total: v.total,
        attempts: Number(v.attempts) || 1,
        at: Number(v.at) || 0,
      };
    }
  }
  const bookmarks: Record<string, boolean> = {};
  const rawBookmarks =
    p.bookmarks && typeof p.bookmarks === "object" && !Array.isArray(p.bookmarks)
      ? (p.bookmarks as Record<string, unknown>)
      : {};
  for (const [k, v] of Object.entries(rawBookmarks)) {
    if (v === true) bookmarks[k] = true;
  }
  const notes: Record<string, string> = {};
  const rawNotes =
    p.notes && typeof p.notes === "object" && !Array.isArray(p.notes)
      ? (p.notes as Record<string, unknown>)
      : {};
  for (const [k, v] of Object.entries(rawNotes)) {
    if (typeof v === "string" && v.trim().length > 0) {
      notes[k] = v.slice(0, MAX_NOTE_LENGTH);
    }
  }
  return {
    completed,
    quizzes,
    bookmarks,
    notes,
    last: typeof p.last === "string" ? p.last : undefined,
  };
}

/** The stored string, read from v2, then migrated from v1 if needed. */
function raw(): string {
  const v2 = safeGet(KEY);
  if (v2) return v2;
  const v1 = safeGet(LEGACY_KEY);
  if (v1) {
    try {
      const migrated = JSON.stringify(normalise(JSON.parse(v1)));
      window.localStorage.setItem(KEY, migrated);
      return migrated;
    } catch {
      return "";
    }
  }
  return "";
}

function subscribe(cb: () => void) {
  window.addEventListener(EVENT, cb);
  window.addEventListener("storage", cb);
  return () => {
    window.removeEventListener(EVENT, cb);
    window.removeEventListener("storage", cb);
  };
}

function parse(s: string): Progress {
  if (!s) return EMPTY;
  try {
    return normalise(JSON.parse(s));
  } catch {
    return EMPTY;
  }
}

function read(): Progress {
  return parse(raw());
}

function write(next: Progress) {
  try {
    window.localStorage.setItem(KEY, JSON.stringify(next));
  } catch {
    /* storage full or blocked: progress is not kept, the page still works */
  }
  window.dispatchEvent(new Event(EVENT));
}

/**
 * Reads the stored string (stable identity while unchanged) and parses it
 * once per change. The server and the first client render both see no
 * progress, so hydration never mismatches; saved state appears after mount.
 */
export function useProgress(): Progress {
  const s = useSyncExternalStore(subscribe, raw, () => "");
  return useMemo(() => parse(s), [s]);
}

export function setLessonDone(key: string, done: boolean) {
  const p = read();
  const completed = { ...p.completed };
  if (done) completed[key] = Date.now();
  else delete completed[key];
  write({ ...p, completed });
}

export function setBookmark(key: string, value: boolean) {
  const p = read();
  const bookmarks = { ...p.bookmarks };
  if (value) bookmarks[key] = true;
  else delete bookmarks[key];
  write({ ...p, bookmarks });
}

export function setNote(key: string, text: string) {
  const p = read();
  const notes = { ...p.notes };
  const clamped = text.slice(0, MAX_NOTE_LENGTH);
  if (clamped.trim().length > 0) notes[key] = clamped;
  else delete notes[key];
  write({ ...p, notes });
}

export function markLastOpened(key: string) {
  const p = read();
  if (p.last !== key) write({ ...p, last: key });
}

/** Keeps the best score, and counts every attempt. */
export function recordQuiz(key: string, correct: number, total: number) {
  const p = read();
  const prev = p.quizzes[key];
  const record: QuizRecord = {
    best: Math.max(correct, prev?.best ?? 0),
    total,
    attempts: (prev?.attempts ?? 0) + 1,
    at: Date.now(),
  };
  write({ ...p, quizzes: { ...p.quizzes, [key]: record } });
}

export function resetProgress() {
  try {
    window.localStorage.removeItem(KEY);
    window.localStorage.removeItem(LEGACY_KEY);
  } catch {
    /* ignore */
  }
  window.dispatchEvent(new Event(EVENT));
}

/** A stable short key for a block of text, used to name a quiz. */
export function hashKey(text: string): string {
  let h = 5381;
  for (let i = 0; i < text.length; i++) h = ((h << 5) + h + text.charCodeAt(i)) | 0;
  return (h >>> 0).toString(36);
}

export function exportProgress(): string {
  return JSON.stringify({ format: FORMAT, version: 2, exportedAt: new Date().toISOString(), data: read() }, null, 2);
}

/** Merges an exported file into this browser. Keeps the earlier completion date and the best quiz score. */
export function importProgress(text: string): { ok: true; added: number } | { ok: false; error: string } {
  let parsed: { format?: string; data?: unknown };
  try {
    parsed = JSON.parse(text);
  } catch {
    return { ok: false, error: "That file is not valid JSON." };
  }
  if (parsed.format !== FORMAT) return { ok: false, error: "That file is not a progress export from this site." };
  const incoming = normalise(parsed.data);
  const current = read();
  let added = 0;
  const completed = { ...current.completed };
  for (const [k, t] of Object.entries(incoming.completed)) {
    if (!(k in completed)) added++;
    completed[k] = k in completed ? Math.min(completed[k] || t, t || completed[k]) : t;
  }
  const quizzes = { ...current.quizzes };
  for (const [k, q] of Object.entries(incoming.quizzes)) {
    const prev = quizzes[k];
    quizzes[k] = prev
      ? { best: Math.max(prev.best, q.best), total: q.total, attempts: prev.attempts + q.attempts, at: Math.max(prev.at, q.at) }
      : q;
  }
  const bookmarks = { ...current.bookmarks };
  for (const [k, v] of Object.entries(incoming.bookmarks ?? {})) {
    if (v) bookmarks[k] = true;
  }
  const notes = { ...current.notes };
  for (const [k, v] of Object.entries(incoming.notes ?? {})) {
    if (!(k in notes) && v.trim().length > 0) notes[k] = v.slice(0, MAX_NOTE_LENGTH);
  }
  write({ completed, quizzes, bookmarks, notes, last: current.last ?? incoming.last });
  return { ok: true, added };
}
