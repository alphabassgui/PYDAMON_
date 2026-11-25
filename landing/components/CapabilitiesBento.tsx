"use client";

import { Container, Eyebrow } from "./ui/primitives";
import { Reveal, Stagger, RevealItem } from "./ui/Reveal";
import { TiltCard } from "./ui/TiltCard";
import { StateLadder } from "./StateLadder";
import {
  DeviceIcon,
  GaugeIcon,
  EvidenceIcon,
  ConsoleIcon,
  SignalIcon,
  ScalesIcon,
} from "./icons/ui";

function CardShell({
  icon: Icon,
  title,
  body,
  children,
  className = "",
}: {
  icon: (p: { className?: string }) => React.ReactNode;
  title: string;
  body: string;
  children?: React.ReactNode;
  className?: string;
}) {
  return (
    <RevealItem className={className}>
      <TiltCard className="h-full rounded-2xl border border-hairline bg-surface">
        <div className="flex h-full flex-col p-7">
          <span className="flex h-11 w-11 items-center justify-center rounded-xl border border-hairline bg-white/[0.02] text-cobalt-soft">
            <Icon className="h-5 w-5" />
          </span>
          <h3 className="mt-5 font-serif text-h3 text-chalk">{title}</h3>
          <p className="mt-2.5 text-caption leading-relaxed text-muted">{body}</p>
          {children && <div className="mt-6 flex-1">{children}</div>}
        </div>
      </TiltCard>
    </RevealItem>
  );
}

export function CapabilitiesBento() {
  return (
    <section id="product" className="py-24 md:py-32">
      <Container>
        <div className="max-w-2xl">
          <Eyebrow className="mb-5">Capabilities</Eyebrow>
          <Reveal delay={0.05}>
            <h2 className="text-balance font-serif text-h2 font-light text-chalk">
              Built for exam halls, not demos.
            </h2>
          </Reveal>
        </div>

        <Stagger
          stagger={0.08}
          className="mt-14 grid grid-cols-1 gap-4 md:grid-cols-6"
        >
          {/* suspicion scoring — wide, shows the ladder */}
          <CardShell
            icon={GaugeIcon}
            title="Suspicion scoring over time"
            body="A gradual, hysteretic score separates a passing glance from sustained evidence, projecting onto a three-state ladder."
            className="md:col-span-4"
          >
            <div className="rounded-xl border border-hairline bg-ink/50 p-5">
              <StateLadder size="sm" />
              <div className="mt-4 h-1.5 overflow-hidden rounded-full bg-black/40">
                <div className="h-full w-[46%] rounded-full bg-state-review" />
              </div>
              <p className="mt-2 font-mono text-[0.6rem] text-muted">
                risk 47.0 · REVIEW · hysteresis prevents flicker
              </p>
            </div>
          </CardShell>

          <CardShell
            icon={DeviceIcon}
            title="Real-time device detection"
            body="Phones and laptops out of the box; tablets after fine-tuning. Tracked in context of the nearest student."
            className="md:col-span-2"
          />

          <CardShell
            icon={EvidenceIcon}
            title="Automatic evidence log"
            body="Every escalation writes a row to a local SQLite event log and saves a pre/post-roll MP4 clip."
            className="md:col-span-2"
          >
            <div className="space-y-1.5 rounded-xl border border-hairline bg-ink/50 p-4 font-mono text-[0.6rem] text-muted">
              <div className="flex justify-between">
                <span className="text-state-risk">events.db</span>
                <span>+ clip_0231.mp4</span>
              </div>
              <div className="flex justify-between">
                <span>12:41:08</span>
                <span>#23 · RISK</span>
              </div>
            </div>
          </CardShell>

          <CardShell
            icon={ConsoleIcon}
            title="Browser operator console"
            body="Run with --web for an in-browser console: annotated feed, live incident queue and calibration sliders."
            className="md:col-span-2"
          />

          <CardShell
            icon={SignalIcon}
            title="Webcam or CCTV (RTSP)"
            body="A laptop webcam for small rooms, or an existing IP camera over RTSP for larger halls. No cloud upload."
            className="md:col-span-2"
          />

          {/* human-in-the-loop — wide close */}
          <CardShell
            icon={ScalesIcon}
            title="Human-in-the-loop by design"
            body="PY-DAMON never auto-accuses. Every state is an attention priority — a proctor makes the call, always."
            className="md:col-span-6"
          />
        </Stagger>
      </Container>
    </section>
  );
}
