import { type ReactNode, useEffect, useId, useRef, useState } from "react";
import { GLOSSARY, type TermId } from "../lib/guide";

interface Props {
  id: TermId;
  children?: ReactNode;
  /** Accessible name when the visible content is not the word itself (e.g. a "?" icon). */
  label?: string;
}

/** A jargon word with a tap-to-open definition. A button, so it works by keyboard and touch. */
export function Term({ id, children, label }: Props) {
  const [open, setOpen] = useState(false);
  const popId = useId();
  const ref = useRef<HTMLSpanElement>(null);
  const entry = GLOSSARY[id];

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    const onClick = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("keydown", onKey);
    document.addEventListener("mousedown", onClick);
    return () => {
      document.removeEventListener("keydown", onKey);
      document.removeEventListener("mousedown", onClick);
    };
  }, [open]);

  return (
    <span className="term" ref={ref}>
      <button
        type="button"
        className={label ? "term-word term-icon" : "term-word"}
        aria-label={label}
        aria-expanded={open}
        aria-controls={popId}
        onClick={() => setOpen((v) => !v)}
      >
        {children ?? entry.term}
      </button>
      {open && (
        <span id={popId} role="note" className="term-pop">
          <strong>{entry.term}</strong> {entry.definition}
        </span>
      )}
    </span>
  );
}
