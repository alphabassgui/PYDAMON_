"use client";

import { useRef } from "react";
import {
  motion,
  useMotionValue,
  useSpring,
  useReducedMotion,
} from "framer-motion";

type MagneticButtonProps = {
  children: React.ReactNode;
  href?: string;
  onClick?: () => void;
  variant?: "primary" | "ghost";
  className?: string;
  "aria-label"?: string;
  download?: boolean;
};

const base =
  "relative inline-flex items-center justify-center gap-2 rounded-full px-6 py-3 text-caption font-medium tracking-tight transition-colors duration-200 will-change-transform focus-visible:outline-2 focus-visible:outline-cobalt";

const styles = {
  primary: "bg-cobalt text-white shadow-glow hover:bg-cobalt-soft",
  ghost:
    "border border-hairline bg-white/[0.02] text-chalk hover:bg-white/[0.06] hover:border-white/20",
};

/** Primary CTA that leans toward the cursor; static under reduced motion. */
export function MagneticButton({
  children,
  href,
  onClick,
  variant = "primary",
  className = "",
  download,
  ...rest
}: MagneticButtonProps) {
  const reduce = useReducedMotion();
  const ref = useRef<HTMLElement>(null);

  const x = useMotionValue(0);
  const y = useMotionValue(0);
  const sx = useSpring(x, { stiffness: 220, damping: 16 });
  const sy = useSpring(y, { stiffness: 220, damping: 16 });

  function handleMove(e: React.PointerEvent) {
    if (reduce || e.pointerType !== "mouse") return;
    const el = ref.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    x.set((e.clientX - (rect.left + rect.width / 2)) * 0.3);
    y.set((e.clientY - (rect.top + rect.height / 2)) * 0.3);
  }

  function reset() {
    x.set(0);
    y.set(0);
  }

  const classes = `${base} ${styles[variant]} ${className}`;
  const motionStyle = reduce ? undefined : { x: sx, y: sy };

  if (href) {
    return (
      <motion.a
        ref={ref as React.Ref<HTMLAnchorElement>}
        href={href}
        download={download}
        onPointerMove={handleMove}
        onPointerLeave={reset}
        style={motionStyle}
        className={classes}
        {...rest}
      >
        {children}
      </motion.a>
    );
  }

  return (
    <motion.button
      ref={ref as React.Ref<HTMLButtonElement>}
      type="button"
      onClick={onClick}
      onPointerMove={handleMove}
      onPointerLeave={reset}
      style={motionStyle}
      className={classes}
      {...rest}
    >
      {children}
    </motion.button>
  );
}
