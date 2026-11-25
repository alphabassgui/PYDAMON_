import { Container, Eyebrow } from "./ui/primitives";
import { Reveal, Stagger, RevealItem } from "./ui/Reveal";
import { CameraIcon, GaugeIcon, HumanIcon } from "./icons/ui";

const STEPS = [
  {
    num: "01",
    icon: CameraIcon,
    title: "Point a camera at the hall",
    body: "Use a USB webcam at the front, or an existing CCTV / IP camera over RTSP. No new hardware if a stream is already available.",
  },
  {
    num: "02",
    icon: GaugeIcon,
    title: "PY-DAMON detects devices and scores suspicion",
    body: "Phones and laptops (tablets after fine-tuning) are detected near each student. Suspicion accumulates gradually over time — a single frame never jumps a student to Cheating Risk.",
  },
  {
    num: "03",
    icon: HumanIcon,
    title: "The proctor reviews flags and decides",
    body: "Review and Cheating Risk flags surface in the operator console. The proctor confirms, clears, or escalates. PY-DAMON records; it never accuses.",
  },
];

export function HowItWorks() {
  return (
    <section id="how" className="py-24 md:py-32">
      <Container>
        <div className="max-w-2xl">
          <Eyebrow className="mb-5">Three steps</Eyebrow>
          <Reveal delay={0.05}>
            <h2 className="text-balance font-serif text-h2 font-light text-chalk">
              How it works.
            </h2>
          </Reveal>
        </div>

        <Stagger stagger={0.12} className="mt-14 grid gap-px overflow-hidden rounded-2xl border border-hairline bg-hairline md:grid-cols-3">
          {STEPS.map((s) => (
            <RevealItem key={s.num} className="relative bg-surface p-8">
              <div className="flex items-center justify-between">
                <span className="font-mono text-mono-label text-cobalt-soft">
                  STEP {s.num}
                </span>
                <span className="text-silver/40">
                  <s.icon className="h-6 w-6" />
                </span>
              </div>
              <h3 className="mt-8 font-serif text-h3 text-chalk">{s.title}</h3>
              <p className="mt-3 text-caption leading-relaxed text-muted">
                {s.body}
              </p>
            </RevealItem>
          ))}
        </Stagger>
      </Container>
    </section>
  );
}
