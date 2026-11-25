"use client";

import { useEffect, useRef, useState } from "react";
import { useInView, useReducedMotion } from "framer-motion";

type CountUpProps = {
  /** Target numeric value, or null for a non-numeric placeholder like "[stat]". */
  value: number | null;
  placeholder?: string;
  suffix?: string;
  prefix?: string;
  decimals?: number;
  duration?: number;
  className?: string;
};

/** Counts from 0 to `value` when scrolled into view. For placeholder stats
 *  (value = null) it still animates a dummy sweep, then settles on the
 *  placeholder label so no fake figure is ever shown. */
export function CountUp({
  value,
  placeholder = "[stat]",
  suffix = "",
  prefix = "",
  decimals = 0,
  duration = 1.6,
  className = "",
}: CountUpProps) {
  const reduce = useReducedMotion();
  const ref = useRef<HTMLSpanElement>(null);
  const inView = useInView(ref, { once: true, amount: 0.6 });
  const [display, setDisplay] = useState<string>(
    value === null ? placeholder : `${prefix}0${suffix}`,
  );

  useEffect(() => {
    if (!inView) return;

    // Non-numeric placeholder: brief scramble, then land on the label.
    if (value === null) {
      if (reduce) {
        setDisplay(placeholder);
        return;
      }
      let raf = 0;
      const start = performance.now();
      const tick = (now: number) => {
        const t = Math.min((now - start) / (duration * 1000), 1);
        if (t < 1) {
          const n = Math.floor(10 + Math.random() * 89);
          setDisplay(`${prefix}${n}${suffix}`);
          raf = requestAnimationFrame(tick);
        } else {
          setDisplay(placeholder);
        }
      };
      raf = requestAnimationFrame(tick);
      return () => cancelAnimationFrame(raf);
    }

    if (reduce) {
      setDisplay(`${prefix}${value.toFixed(decimals)}${suffix}`);
      return;
    }

    let raf = 0;
    const start = performance.now();
    const tick = (now: number) => {
      const t = Math.min((now - start) / (duration * 1000), 1);
      const eased = 1 - Math.pow(1 - t, 3);
      const current = value * eased;
      setDisplay(`${prefix}${current.toFixed(decimals)}${suffix}`);
      if (t < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [inView, value, reduce, decimals, duration, placeholder, prefix, suffix]);

  return (
    <span ref={ref} className={className}>
      {display}
    </span>
  );
}
