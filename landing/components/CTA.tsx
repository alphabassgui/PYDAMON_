import { Container } from "./ui/primitives";
import { Reveal } from "./ui/Reveal";
import { MagneticButton } from "./ui/MagneticButton";
import { AnimatedGrid } from "./ui/AnimatedGrid";
import { DownloadIcon } from "./icons/ui";

export function CTA() {
  return (
    <section
      id="download"
      className="relative overflow-hidden border-y border-hairline py-28 md:py-36"
    >
      <AnimatedGrid variant="dots" />

      <Container className="relative">
        <div className="mx-auto max-w-3xl text-center">
          <Reveal>
            <h2 className="text-balance font-serif text-display font-light leading-[1.02] text-chalk">
              Protect exam integrity.
              <br />
              <span className="italic text-muted">Download PY-DAMON.</span>
            </h2>
          </Reveal>
          <Reveal delay={0.08}>
            <p className="mx-auto mt-6 max-w-xl text-pretty text-body text-muted">
              Open-source. Runs locally in your exam hall — no cloud upload, no
              student data leaves the machine.
            </p>
          </Reveal>
          <Reveal delay={0.15}>
            <div className="mt-10 flex flex-col items-center justify-center gap-3 sm:flex-row">
              {/* TODO: GitHub Release PYDAMON_.zip */}
              <MagneticButton href="#" className="px-8 py-4 text-body">
                Download for Windows
                <DownloadIcon className="h-4 w-4" />
              </MagneticButton>
              <span className="font-mono text-[0.7rem] tracking-wide text-slate">
                Windows · Python 3.11+ · GPU optional (CUDA; CPU fallback)
              </span>
            </div>
          </Reveal>
        </div>
      </Container>
    </section>
  );
}
