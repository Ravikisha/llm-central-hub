"use client";

import Link from "next/link";
import { useEffect, useId, useMemo, useRef, useState } from "react";

export interface SearchItem {
  href: string;
  title: string;
  course: string;
  code: string;
  available: boolean;
}

/** Lesson search (M3 search bar). Press "/" anywhere to focus it. */
export function Search({ items }: { items: SearchItem[] }) {
  const [q, setQ] = useState("");
  const [open, setOpen] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const listId = useId();

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      const tag = (e.target as HTMLElement).tagName;
      if (e.key === "/" && tag !== "INPUT" && tag !== "TEXTAREA") {
        e.preventDefault();
        input.current?.focus();
      }
      if (e.key === "Escape") {
        setOpen(false);
        input.current?.blur();
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const results = useMemo(() => {
    const term = q.trim().toLowerCase();
    if (!term) return [];
    return items
      .filter((i) => `${i.title} ${i.course} ${i.code}`.toLowerCase().includes(term))
      .slice(0, 8);
  }, [q, items]);

  return (
    <div className="search" role="search">
      <div className="search__field">
        <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false" className="search__icon">
          <circle cx="11" cy="11" r="6.5" />
          <path d="M20 20l-4.2-4.2" />
        </svg>
        <input
          ref={input}
          type="search"
          className="search__input"
          placeholder="Search lessons"
          value={q}
          onChange={(e) => {
            setQ(e.target.value);
            setOpen(true);
          }}
          onFocus={() => setOpen(true)}
          onBlur={() => setTimeout(() => setOpen(false), 120)}
          role="combobox"
          aria-expanded={open && results.length > 0}
          aria-controls={listId}
          aria-autocomplete="list"
        />
        <kbd className="search__key" aria-hidden="true">/</kbd>
      </div>
      {open && results.length > 0 ? (
        <ul id={listId} className="search__results" role="listbox">
          {results.map((r) => (
            <li key={r.href} role="option" aria-selected="false">
              <Link href={r.href} onMouseDown={(e) => e.preventDefault()} onClick={() => setQ("")}>
                <span className="search__title">{r.title}</span>
                <span className="search__meta">
                  {r.code}, {r.course}
                  {r.available ? "" : ", being written"}
                </span>
              </Link>
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

export interface NavLink {
  href: string;
  label: string;
}

/**
 * Narrow-screen menu button and its list. Lives here because this file is the
 * client boundary; Header.tsx stays a server component (it reads the search index).
 * Hidden by CSS at wide widths, where the inline nav is shown instead.
 */
export function NavMenu({ links }: { links: NavLink[] }) {
  const [open, setOpen] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  const panelId = useId();

  useEffect(() => {
    if (!open) return;
    function onKey(e: KeyboardEvent) {
      if (e.key === "Escape") {
        setOpen(false);
        button.current?.focus();
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open]);

  return (
    <>
      <button
        ref={button}
        type="button"
        className="top-bar__menu-btn"
        aria-expanded={open}
        aria-controls={panelId}
        aria-label="Menu"
        onClick={() => setOpen((o) => !o)}
      >
        <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">
          {open ? <path d="M6 6l12 12M18 6L6 18" /> : <path d="M4 7h16M4 12h16M4 17h16" />}
        </svg>
      </button>
      <div id={panelId} className="top-bar__sheet" hidden={!open}>
        <ul>
          {links.map((link) => (
            <li key={link.href}>
              <Link href={link.href} onClick={() => setOpen(false)}>
                {link.label}
              </Link>
            </li>
          ))}
        </ul>
      </div>
    </>
  );
}
