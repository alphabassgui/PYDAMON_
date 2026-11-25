import Image from "next/image";
import { Container } from "./ui/primitives";

const COLUMNS = [
  {
    head: "Product",
    links: ["How it works", "Capabilities", "Download", "Privacy & ethics"],
  },
  {
    head: "Resources",
    links: ["[PLACEHOLDER]", "[PLACEHOLDER]", "[PLACEHOLDER]"],
  },
  {
    head: "Organisation",
    links: ["[PLACEHOLDER]", "[PLACEHOLDER]", "[ORG / CONTACT PLACEHOLDER]"],
  },
];

export function Footer() {
  return (
    <footer className="relative overflow-hidden border-t border-hairline pt-20">
      <Container>
        <div className="grid gap-12 pb-16 md:grid-cols-[1.4fr_repeat(3,1fr)]">
          <div>
            {/* Replace /public/logo-white.svg with the real white wordmark. */}
            <Image
              src="/logo-white.svg"
              alt="PY-DAMON"
              width={168}
              height={28}
              className="h-7 w-auto"
            />
            <p className="mt-5 max-w-xs text-caption leading-relaxed text-muted">
              A human-assist tool for exam integrity — it supports proctors, it
              does not replace them.
            </p>
          </div>

          {COLUMNS.map((col) => (
            <nav key={col.head} aria-label={col.head}>
              <h3 className="font-mono text-mono-label uppercase text-slate">
                {col.head}
              </h3>
              <ul className="mt-5 space-y-3">
                {col.links.map((l, i) => (
                  <li key={`${col.head}-${i}`}>
                    {/* TODO: real destination */}
                    <a
                      href="#"
                      className="text-caption text-muted transition-colors hover:text-chalk"
                    >
                      {l}
                    </a>
                  </li>
                ))}
              </ul>
            </nav>
          ))}
        </div>

        <div className="flex flex-col-reverse items-start justify-between gap-4 border-t border-hairline py-8 md:flex-row md:items-center">
          <p className="font-mono text-[0.7rem] text-slate">
            © {new Date().getFullYear()} PY-DAMON · Open-source exam-integrity
            tooling.
          </p>
          <p className="font-mono text-[0.7rem] text-slate">
            [ORG / CONTACT PLACEHOLDER]
          </p>
        </div>
      </Container>

      {/* Large dotted wordmark motif */}
      <div
        aria-hidden
        className="pointer-events-none select-none px-6 md:px-10"
      >
        <div
          className="bg-dotgrid bg-clip-text text-center font-serif text-[clamp(3.5rem,18vw,16rem)] font-semibold leading-none tracking-tight text-transparent"
          style={{ WebkitTextFillColor: "transparent" }}
        >
          PY-DAMON
        </div>
      </div>
    </footer>
  );
}
