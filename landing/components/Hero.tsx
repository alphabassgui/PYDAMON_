"use client";

import dynamic from "next/dynamic";
import { motion } from "framer-motion";
import { Container } from "./ui/primitives";
import { MagneticButton } from "./ui/MagneticButton";
import { StateLadder } from "./StateLadder";
import { AnimatedGrid } from "./ui/AnimatedGrid";
import { DownloadIcon, ArrowRightIcon } from "./icons/ui";
import { fadeRise, staggerContainer, EASE_OUT } from "@/lib/motion";

const ConsoleDemo = dynamic(
  () => import("./ConsoleDemo").then((m) => m.ConsoleDemo),
  {
    ssr: false,
    loading: () => (
      <div className="aspect-[16/10] w-full rounded-2xl border border-hairline bg-surface md:aspect-[16/8]" />
    ),
  },
);

export function Hero() {
  return (
    <section
      id="top"
      className="relative overflow-hidden pb-24 pt-36 md:pb-32 md:pt-44"
    >
      <AnimatedGrid variant="grid" className="opacity-[0.55]" />

      <Container className="relative">
        <motion.div
          initial="hidden"
          animate="show"
          variants={staggerContainer(0.1, 0.05)}
          className="mx-auto max-w-4xl text-center"
        >
          <motion.div variants={fadeRise} className="flex justify-center">
            <span className="inline-flex items-center gap-2.5 rounded-full border border-hairline bg-white/[0.03] px-3.5 py-1.5 font-mono text-mono-label uppercase text-muted">
              <span className="h-1.5 w-1.5 rounded-full bg-cobalt shadow-[0_0_10px_2px_rgba(45,91,255,0.6)]" />
              Exam-integrity monitor · Human-in-the-loop
            </span>
          </motion.div>

          <motion.h1
            variants={fadeRise}
            className="mt-7 text-balance font-serif text-display font-light text-chalk"
          >
            Real-time exam integrity,
            <br className="hidden sm:block" /> watched by AI,{" "}
            <span className="italic text-muted">decided by humans.</span>
          </motion.h1>

          <motion.p
            variants={fadeRise}
            className="mx-auto mt-6 max-w-xl text-pretty text-body text-muted"
          >
            PY-DAMON watches the room, flags suspicious device use, and leaves
            every decision to the proctor — it never auto-accuses.
          </motion.p>

          <motion.div
            variants={fadeRise}
            className="mt-9 flex flex-col items-center justify-center gap-3 sm:flex-row"
          >
            {/* TODO: GitHub Release PYDAMON_.zip */}
            <MagneticButton href="#" className="px-7 py-3.5">
              Download PY-DAMON
              <DownloadIcon className="h-4 w-4" />
            </MagneticButton>
            <MagneticButton href="#how" variant="ghost" className="px-7 py-3.5">
              See how it works
              <ArrowRightIcon className="h-4 w-4" />
            </MagneticButton>
          </motion.div>

          <motion.div variants={fadeRise} className="mt-6 flex justify-center">
            <span className="font-mono text-[0.7rem] tracking-wide text-slate">
              Windows · Python 3.11+ · GPU optional
            </span>
          </motion.div>

          <motion.div variants={fadeRise} className="mt-10 flex justify-center">
            <StateLadder />
          </motion.div>
        </motion.div>

        {/* showpiece */}
        <motion.div
          initial={{ opacity: 0, y: 40, scale: 0.98 }}
          animate={{ opacity: 1, y: 0, scale: 1 }}
          transition={{ duration: 1, ease: EASE_OUT, delay: 0.5 }}
          className="mx-auto mt-16 max-w-5xl"
        >
          <ConsoleDemo />
        </motion.div>
      </Container>
    </section>
  );
}
