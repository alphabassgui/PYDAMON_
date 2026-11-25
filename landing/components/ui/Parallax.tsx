"use client";

import { useRef } from "react";
import {
  motion,
  useScroll,
  useTransform,
  useReducedMotion,
} from "framer-motion";

type ParallaxProps = {
  children: React.ReactNode;
  /** Pixel offset applied across the element's scroll through the viewport. */
  offset?: number;
  className?: string;
};

/** Translates its children on the Y axis as the section scrolls through the
 *  viewport. No movement under reduced motion. */
export function Parallax({ children, offset = 60, className = "" }: ParallaxProps) {
  const reduce = useReducedMotion();
  const ref = useRef<HTMLDivElement>(null);
  const { scrollYProgress } = useScroll({
    target: ref,
    offset: ["start end", "end start"],
  });
  const y = useTransform(scrollYProgress, [0, 1], [offset, -offset]);

  return (
    <div ref={ref} className={className}>
      <motion.div style={reduce ? undefined : { y }}>{children}</motion.div>
    </div>
  );
}
