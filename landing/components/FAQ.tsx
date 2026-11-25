"use client";

import { useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Container, Eyebrow } from "./ui/primitives";
import { Reveal } from "./ui/Reveal";
import { ChevronDownIcon } from "./icons/ui";

const FAQS = [
  {
    q: "What does it detect?",
    a: "Phones and laptops near students out of the box, and tablets after fine-tuning. Detections are scored in the context of the nearest student rather than treated as isolated objects.",
  },
  {
    q: "Does it accuse students?",
    a: "No. PY-DAMON never auto-accuses. Each state — Normal, Review, Cheating Risk — is an attention priority for a human proctor, who confirms, clears, or escalates every flag.",
  },
  {
    q: "Webcam or CCTV?",
    a: "Either. Use a USB webcam for a small room, or connect to an existing CCTV / IP camera over RTSP for a larger hall. No new hardware is required if a stream already exists.",
  },
  {
    q: "What are the requirements?",
    a: "Windows with Python 3.11 or newer. A GPU is optional — an NVIDIA CUDA GPU accelerates detection, and there is a CPU fallback for smaller models. Delivered as a downloadable ZIP.",
  },
  {
    q: "Where does the footage go?",
    a: "Nowhere external. Processing is local by default; video and the SQLite event log stay on the machine running PY-DAMON. Retention and disclosure follow the institution's own policy.",
  },
];

function Item({
  q,
  a,
  open,
  onToggle,
  index,
}: {
  q: string;
  a: string;
  open: boolean;
  onToggle: () => void;
  index: number;
}) {
  const panelId = `faq-panel-${index}`;
  const btnId = `faq-btn-${index}`;
  return (
    <div className="border-b border-hairline">
      <h3>
        <button
          id={btnId}
          type="button"
          aria-expanded={open}
          aria-controls={panelId}
          onClick={onToggle}
          className="flex w-full items-center justify-between gap-4 py-6 text-left"
        >
          <span className="font-serif text-h4 text-chalk md:text-h3">{q}</span>
          <span
            className={`shrink-0 text-muted transition-transform duration-300 ${
              open ? "rotate-180 text-cobalt-soft" : ""
            }`}
          >
            <ChevronDownIcon className="h-5 w-5" />
          </span>
        </button>
      </h3>
      <AnimatePresence initial={false}>
        {open && (
          <motion.div
            id={panelId}
            role="region"
            aria-labelledby={btnId}
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.3, ease: [0.22, 1, 0.36, 1] }}
            className="overflow-hidden"
          >
            <p className="max-w-2xl pb-6 text-body leading-relaxed text-muted">
              {a}
            </p>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

export function FAQ() {
  const [open, setOpen] = useState<number | null>(0);

  return (
    <section id="faq" className="py-24 md:py-32">
      <Container>
        <div className="grid gap-12 md:grid-cols-[0.8fr_1.2fr]">
          <div>
            <Eyebrow className="mb-5">FAQ</Eyebrow>
            <Reveal delay={0.05}>
              <h2 className="text-balance font-serif text-h2 font-light text-chalk">
                Questions, answered plainly.
              </h2>
            </Reveal>
          </div>

          <Reveal delay={0.1}>
            <div>
              {FAQS.map((f, i) => (
                <Item
                  key={f.q}
                  index={i}
                  q={f.q}
                  a={f.a}
                  open={open === i}
                  onToggle={() => setOpen(open === i ? null : i)}
                />
              ))}
            </div>
          </Reveal>
        </div>
      </Container>
    </section>
  );
}
