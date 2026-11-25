"use client";

import { useEffect, useState } from "react";
import { motion, useReducedMotion } from "framer-motion";

const STEPS = [
  { key: "NORMAL", label: "Normal", color: "var(--state-normal)" },
  { key: "REVIEW", label: "Review", color: "var(--state-review)" },
  { key: "RISK", label: "Cheating Risk", color: "var(--state-risk)" },
] as const;

type StateLadderProps = {
  /** External active index (0-2). When provided, the ladder stops auto-cycling. */
  active?: number;
  className?: string;
  size?: "sm" | "md";
};

/** The signature suspicion ladder. Auto-advances on a loop unless `active` is
 *  controlled or reduced motion is preferred (then it rests on Review). */
export function StateLadder({
  active,
  className = "",
  size = "md",
}: StateLadderProps) {
  const reduce = useReducedMotion();
  const [auto, setAuto] = useState(0);
  const controlled = active !== undefined;
  const current = controlled ? active! : auto;

  useEffect(() => {
    if (controlled || reduce) return;
    const id = setInterval(() => setAuto((i) => (i + 1) % STEPS.length), 2000);
    return () => clearInterval(id);
  }, [controlled, reduce]);

  useEffect(() => {
    if (reduce && !controlled) setAuto(1);
  }, [reduce, controlled]);

  const dot = size === "sm" ? "h-2.5 w-2.5" : "h-3 w-3";
  const text = size === "sm" ? "text-[0.7rem]" : "text-caption";

  return (
    <div
      role="img"
      aria-label="Suspicion ladder: Normal, Review, Cheating Risk"
      className={`flex items-center gap-2 ${className}`}
    >
      {STEPS.map((step, i) => {
        const isActive = i === current;
        return (
          <div key={step.key} className="flex items-center gap-2">
            <div
              className={`flex items-center gap-2 rounded-full border px-3 py-1.5 transition-colors duration-500 ${
                isActive ? "border-white/15 bg-white/[0.04]" : "border-transparent"
              }`}
            >
              <span className="relative inline-flex">
                <span
                  className={`${dot} rounded-full`}
                  style={{
                    backgroundColor: step.color,
                    opacity: isActive ? 1 : 0.3,
                  }}
                />
                {isActive && !reduce && (
                  <motion.span
                    className={`absolute inset-0 ${dot} rounded-full`}
                    style={{ backgroundColor: step.color }}
                    initial={{ scale: 1, opacity: 0.7 }}
                    animate={{ scale: 2.4, opacity: 0 }}
                    transition={{ duration: 1.6, repeat: Infinity, ease: "easeOut" }}
                  />
                )}
              </span>
              <span
                className={`font-mono uppercase tracking-[0.14em] ${text} transition-colors duration-500 ${
                  isActive ? "text-chalk" : "text-muted"
                }`}
              >
                {step.label}
              </span>
            </div>
            {i < STEPS.length - 1 && (
              <span
                aria-hidden
                className="h-px w-5 bg-gradient-to-r from-white/20 to-white/5 md:w-8"
              />
            )}
          </div>
        );
      })}
    </div>
  );
}
