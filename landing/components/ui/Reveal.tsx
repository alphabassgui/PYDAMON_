"use client";

import { motion, useReducedMotion, type HTMLMotionProps } from "framer-motion";
import { fadeRise, fadeOnly, staggerContainer, viewportOnce } from "@/lib/motion";

type RevealProps = HTMLMotionProps<"div"> & {
  /** Delay before this element animates in (seconds). */
  delay?: number;
  as?: "div" | "section" | "li" | "span" | "ul" | "ol";
};

/** Single element that rises + fades into view once (fade-only under reduced motion). */
export function Reveal({ delay = 0, as = "div", children, ...rest }: RevealProps) {
  const reduce = useReducedMotion();
  const MotionTag = motion[as] as typeof motion.div;
  const variants = reduce ? fadeOnly : fadeRise;

  return (
    <MotionTag
      initial="hidden"
      whileInView="show"
      viewport={viewportOnce}
      variants={variants}
      transition={delay ? { delay } : undefined}
      {...rest}
    >
      {children}
    </MotionTag>
  );
}

type StaggerProps = HTMLMotionProps<"div"> & {
  stagger?: number;
  delay?: number;
  as?: "div" | "section" | "ul" | "ol";
};

/** Container that staggers Reveal/RevealItem children into view. */
export function Stagger({
  stagger = 0.08,
  delay = 0,
  as = "div",
  children,
  ...rest
}: StaggerProps) {
  const MotionTag = motion[as] as typeof motion.div;
  return (
    <MotionTag
      initial="hidden"
      whileInView="show"
      viewport={viewportOnce}
      variants={staggerContainer(stagger, delay)}
      {...rest}
    >
      {children}
    </MotionTag>
  );
}

type ItemProps = HTMLMotionProps<"div"> & {
  as?: "div" | "li" | "span";
};

/** Child of <Stagger> — inherits the container's timeline. */
export function RevealItem({ as = "div", children, ...rest }: ItemProps) {
  const reduce = useReducedMotion();
  const MotionTag = motion[as] as typeof motion.div;
  return (
    <MotionTag variants={reduce ? fadeOnly : fadeRise} {...rest}>
      {children}
    </MotionTag>
  );
}
