"use client";

import { useState } from "react";
import Image from "next/image";
import { motion, useMotionValueEvent, useScroll } from "framer-motion";
import { MagneticButton } from "./ui/MagneticButton";
import { DownloadIcon } from "./icons/ui";

const LINKS = [
  { label: "Product", href: "#product" },
  { label: "How it works", href: "#how" },
  { label: "Download", href: "#download" },
];

export function Nav() {
  const { scrollY } = useScroll();
  const [scrolled, setScrolled] = useState(false);
  const [open, setOpen] = useState(false);

  useMotionValueEvent(scrollY, "change", (y) => {
    setScrolled(y > 24);
  });

  return (
    <motion.header
      initial={{ y: -80, opacity: 0 }}
      animate={{ y: 0, opacity: 1 }}
      transition={{ duration: 0.6, ease: [0.22, 1, 0.36, 1], delay: 0.1 }}
      className="fixed inset-x-0 top-0 z-50"
    >
      <div
        className={`transition-all duration-300 ${
          scrolled
            ? "border-b border-hairline bg-ink/70 backdrop-blur-xl"
            : "border-b border-transparent bg-transparent"
        }`}
      >
        <nav
          aria-label="Primary"
          className="mx-auto flex max-w-container items-center justify-between px-6 py-4 md:px-10"
        >
          <a
            href="#top"
            aria-label="PY-DAMON home"
            className="flex items-center rounded"
          >
            {/* Replace /public/logo-white.svg with the real white wordmark. */}
            <Image
              src="/logo-white.svg"
              alt="PY-DAMON"
              width={168}
              height={28}
              priority
              className="h-7 w-auto"
            />
          </a>

          <div className="hidden items-center gap-8 md:flex">
            <ul className="flex items-center gap-8">
              {LINKS.map((l) => (
                <li key={l.href}>
                  <a
                    href={l.href}
                    className="text-caption text-muted transition-colors hover:text-chalk"
                  >
                    {l.label}
                  </a>
                </li>
              ))}
            </ul>
            {/* TODO: GitHub Release PYDAMON_.zip */}
            <MagneticButton href="#" className="px-5 py-2.5 text-caption">
              Download
              <DownloadIcon className="h-4 w-4" />
            </MagneticButton>
          </div>

          <button
            type="button"
            aria-label={open ? "Close menu" : "Open menu"}
            aria-expanded={open}
            onClick={() => setOpen((v) => !v)}
            className="flex h-10 w-10 items-center justify-center rounded-lg border border-hairline text-chalk md:hidden"
          >
            <span className="relative block h-4 w-5">
              <span
                className={`absolute left-0 top-0 h-0.5 w-5 bg-current transition-transform duration-300 ${
                  open ? "translate-y-[7px] rotate-45" : ""
                }`}
              />
              <span
                className={`absolute left-0 top-[7px] h-0.5 w-5 bg-current transition-opacity duration-300 ${
                  open ? "opacity-0" : ""
                }`}
              />
              <span
                className={`absolute left-0 top-[14px] h-0.5 w-5 bg-current transition-transform duration-300 ${
                  open ? "-translate-y-[7px] -rotate-45" : ""
                }`}
              />
            </span>
          </button>
        </nav>
      </div>

      {/* Mobile menu */}
      <motion.div
        initial={false}
        animate={{ height: open ? "auto" : 0, opacity: open ? 1 : 0 }}
        transition={{ duration: 0.3, ease: [0.22, 1, 0.36, 1] }}
        className="overflow-hidden border-b border-hairline bg-ink/95 backdrop-blur-xl md:hidden"
      >
        <ul className="flex flex-col gap-1 px-6 py-4">
          {LINKS.map((l) => (
            <li key={l.href}>
              <a
                href={l.href}
                onClick={() => setOpen(false)}
                className="block rounded-lg px-3 py-3 text-body text-muted transition-colors hover:bg-white/5 hover:text-chalk"
              >
                {l.label}
              </a>
            </li>
          ))}
          <li className="px-3 pb-2 pt-3">
            {/* TODO: GitHub Release PYDAMON_.zip */}
            <MagneticButton href="#" className="w-full">
              Download PY-DAMON
              <DownloadIcon className="h-4 w-4" />
            </MagneticButton>
          </li>
        </ul>
      </motion.div>
    </motion.header>
  );
}
