"use client";

import { motion, useReducedMotion } from "framer-motion";

type AnimatedGridProps = {
  variant?: "grid" | "dots";
  className?: string;
};

/** Subtle animated backdrop for dark sections. A slow scanline sweeps a fine
 *  grid/dot field. GPU-friendly (transform + opacity only). Static under
 *  reduced motion. */
export function AnimatedGrid({
  variant = "grid",
  className = "",
}: AnimatedGridProps) {
  const reduce = useReducedMotion();
  const field = variant === "dots" ? "bg-dotgrid" : "bg-linegrid";

  return (
    <div
      aria-hidden
      className={`pointer-events-none absolute inset-0 overflow-hidden ${className}`}
    >
      <div className={`absolute inset-0 ${field} mask-fade-y opacity-70`} />

      {!reduce && (
        <motion.div
          className="absolute inset-x-0 h-[36%]"
          style={{
            background:
              "linear-gradient(180deg, transparent, rgba(45,91,255,0.10), transparent)",
          }}
          initial={{ y: "-40%" }}
          animate={{ y: "160%" }}
          transition={{
            duration: 9,
            repeat: Infinity,
            ease: "linear",
            repeatType: "loop",
          }}
        />
      )}

      {/* Radial vignette to seat the field into the page */}
      <div
        className="absolute inset-0"
        style={{
          background:
            "radial-gradient(120% 80% at 50% 0%, transparent 40%, rgba(15,15,15,0.85))",
        }}
      />
    </div>
  );
}
